# Space Coordinates, Reference Frames & Universal Fields

> Verbatim Swift 6 API reference for Boil's interstellar coordinates, non-inertial frames, orbital mechanics, relativity, EM, and thermal radiation.
> Sources: [Boil.swift](../../../swift/Sources/Boil/Boil.swift), [BoilSpaceAndFields.swift](../../../swift/Sources/Boil/BoilSpaceAndFields.swift), [BoilShapesAndBodies.swift](../../../swift/Sources/Boil/BoilShapesAndBodies.swift)
> Exemplars: [SpaceEvaFieldsExemplar.swift](../../../swift/Sources/BoilExemplars/SpaceEvaFieldsExemplar.swift), [AeroRocketThermalExemplar.swift](../../../swift/Sources/BoilExemplars/AeroRocketThermalExemplar.swift)

---

## Interstellar `WorldPos` & `Quatd`

| Constant / Type | Value / Spec |
| --- | --- |
| `WorldPos.cellSize` | `4096.0` m (power-of-two integer lattice `Int64` × 3) |
| `WorldPos.halfCell` | `2048.0` m (canonical local residual in `[-2048, 2048)` m) |
| `WorldPos.invCellSize` | `1.0 / 4096.0` |
| Total span | `±3.7 × 10²²` m (~4 million light-years) with sub-mm local precision |
| `Quatd` (`x, y, z, w`) | IEEE-754 FP64 orientation (`22.7 pm` drift on rotating Earth) |

```swift
// Exact 10^15 m coordinate: zero precision loss on 4096 m lattice
let anchor = WorldPos(cellX: 244_140_625_000, cellY: 0, cellZ: 0, localX: 0, localY: 0, localZ: 0)
let near = WorldPos.meters(1.2, 3.4, -5.6)
let moved = anchor.translated(by: SIMD3<Double>(12.5, 0.0, -4.0))

// Overflow-safe integer cell subtraction BEFORE scaling & FP32 cast:
let relD: SIMD3<Double> = moved.relativeOffset(from: anchor)
let relF: SIMD3<Float> = moved.relativeOffset(from: camera.origin) // type annotation required!
```

> **Gotcha — Overload Disambiguation & `toSIMD3Double()`:** `relativeOffset(from:)` is overloaded on return type (`SIMD3<Double>` vs `SIMD3<Float>`); always annotate or infer the target type. Never feed `toSIMD3Double()` into Metal 4 vertex buffers at large cell coordinates — always subtract `camera.origin` via `relativeOffset(from:)`.

---

## Hierarchical `ReferenceFrame`

Supports nested parent chains with full Coriolis (`-2ω×v`), centrifugal (`-ω×(ω×r)`), and Euler (`-α×r`) acceleration transport. Rejects cyclic parent links.

```swift
let habFrame = try world.createFrame(
	parent: .invalid,                  // chain onto another frame handle for nested ships/turrets
	localOrigin: habitatCenter,
	localVelocity: .zero,
	localAcceleration: .zero,
	localRotation: .identity,
	localOmega: Vec3d(x: 0, y: 0.45, z: 0), // rad/s
	localAlpha: .zero                  // rad/s²
)
let probe = try world.createBody(BodyDesc(
	shape: sphereShape,
	position: habitatCenter.translated(by: SIMD3<Double>(1.1, 0.45, 0)),
	linearVelocity: Vec3d(x: 0.55, y: 0, z: 0),
	frame: habFrame,
	motionType: .dynamic,
	mass: 1.0,
	linearDamping: 0.0,
	angularDamping: 0.0
))
try world.setBodyCanSleep(probe, canSleep: false)
try world.setFrameKinematics(
	habFrame,
	velocity: Vec3d(x: 0, y: 0, z: 2.0),
	acceleration: .zero,
	angularVelocity: Vec3d(x: 0, y: 0.45, z: 0),
	angularAcceleration: .zero
)
let ws: FrameWorldState = try world.frameWorldState(habFrame)
// FrameWorldState: origin (WorldPos), linearVelocity, linearAcceleration, rotation (Quatd),
//   angularVelocity, angularAcceleration
try world.reparentFrame(childFrame, newParent: habFrame)
let completedSteps: UInt64 = world.stepCount
try world.destroyFrame(habFrame)
```

---

## Gravity Fields (Uniform, N-Body & Oblate J2)

```swift
// Zero uniform gravity for orbital/deep-space worlds
world.setUniformGravity(.zero)

// Simple point-mass Newtonian source (GM in m³/s²)
let srcId = try world.addGravitySource(
	center: planetCenter,
	muGM: 3.986004418e14,
	surfaceRadius: 6_371_000.0,
	softening: 0.0
)

// Extended mutual N-body + oblate J2 nodal precession source
let j2Id = try world.addGravitySourceEx(
	center: planetCenter,
	muGM: 72.0,
	surfaceRadius: 2.6,
	softening: 0.0,
	j2: 0.02,                               // dimensionless zonal harmonic (Earth ≈ 1.08263e-3)
	equatorialRadius: 2.6,
	spinAxis: Vec3d(x: 0, y: 1, z: 0),
	ownerBody: planetBody                   // tracks live body pose & excludes self-attraction
)

let g: Vec3d = world.sampleGravity(at: probePos)
try world.setGravitySourceCenter(id: j2Id, center: newPlanetPos)
try world.setGravitySourceActive(id: srcId, active: false)
world.clearGravitySources()
```

---

## Analytic Kepler Orbital Rails (Time-Warp)

Uses universal-variable Stumpff functions (`stumpff_c`, `stumpff_s`) for closed-form elliptic/parabolic/hyperbolic coasting with `<1e-12` error over arbitrarily long `dt`.

```swift
// Snapshot two-body state into FrozenCoastState (primaryPos/Vel, relPos/Vel, rotation, angularVelocity)
let frozen: FrozenCoastState = try world.freezeToOrbitalRails(
	satelliteBody,
	primaryPos: planetCenter,
	primaryVel: .zero
)

// Advance by dt seconds (e.g., 2.0 s, 3600 s, days) and restore live dynamic state
try world.thawFromOrbitalRails(
	satelliteBody,
	state: frozen,
	dt: 3600.0,
	muGM: planetMuGM,
	primaryPosEnd: planetCenter,
	primaryVelEnd: .zero
)

// Osculating Keplerian orbital elements (`boil_orbital_compute_elements`)
let elements: KeplerElements = try world.computeOrbitalElements(
	satelliteBody,
	primaryPosition: planetCenter,
	primaryVelocity: .zero,
	muGM: planetMuGM
)
// KeplerElements: semiMajorAxis, eccentricity, inclinationRad, periapsisR, apoapsisR, periodS, specificEnergy
```

---

## Special Relativity

```swift
try world.setRelativity(enabled: true, speedOfLightMps: 299_792_458.0) // test value e.g. 100.0 m/s
let tau: Double = try world.bodyProperTime(cruiserBody) // dτ = dt / γ, γ = 1 / sqrt(1 - v²/c²)
```

> **Gotcha — High-β Stability:** Pair relativistic speeds (e.g., `0.85c`, `γ ≈ 1.898`, `τ/t ≈ 0.527`) with `motionQuality: .linearCast`, `linearDamping: 0.0`, `setBodyCanSleep(false)`, and `substeps: 4`. Velocities are Lorentz-clamped strictly below `c`.

---

## Electromagnetism (Boris Cyclotron, Dipoles & Eddy Braking)

```swift
// radiusMeters == 0.0 => global uniform field across the entire world
let regionId = try world.addEmFieldRegion(
	center: emCenter,
	radiusMeters: 16.0,                 // 0.0 for infinite uniform E/B
	electricE: .zero,                   // V/m
	magneticB: Vec3d(x: 0, y: 2.0, z: 0), // Tesla
	active: true
)

// Charge (Boris push), magnetic dipole (Plummer-softened Newton-3rd-law pair force), eddy damping
try world.setEmBody(EmBodyDesc(
	body: ion,
	chargeC: 1.0,
	magneticDipoleLocal: Vec3f(x: 0, y: 24.0, z: 0), // A·m²
	eddyConductivity: 0.35                           // >= 0; 0 disables eddy braking
))

let (electricE, magneticB) = try world.sampleEmField(at: pos)
```

---

## Thermal Radiation, Eclipse, Conduction & Re-Entry Ablation

### Space Radiation, Solar Sails & Conduction Links

```swift
// Star: point source (isDirectional: false, luminosityW) or collimated beam (isDirectional: true)
_ = try world.addThermalStar(
	position: starPos,
	luminosityW: 3.828e26,
	isDirectional: true,
	directionUnit: Vec3d(x: 1, y: 0, z: 0),
	directionalIrradianceWM2: 1361.0
)

// Live spherical occluder (tracks owner body pose automatically)
_ = try world.addThermalOccluder(center: moonPos, radiusMeters: 2.3, owner: moonBody)
let shadowed: Bool = world.isInEclipse(at: testPos)

// Radiative body / reflective solar sail
try world.setThermalBody(ThermalBodyDesc(
	body: sail,
	heatCapacityJK: 5_000.0,
	emissivity: 0.85,
	absorptivity: 0.85,
	reflectivity: 0.0,        // 1.0 for pure specular solar sail
	radiativeAreaM2: 1.0,
	sailAreaM2: 1_200.0,
	sailNormalLocal: Vec3f(x: 1, y: 0, z: 0),
	conductivityWK: 0.0,
	temperatureK: 293.15,
	skidHeatingFraction: 0.5  // fraction of contact friction dissipation entering body
))

// Conservative two-body conduction bridge (preserves C_a*T_a + C_b*T_b)
try world.addThermalLink(bodyA: hotBody, bodyB: coldBody, conductanceWK: 500.0)
let tempK: Double = world.thermalTemperature(hotBody)
```

### Hypersonic Sutton-Graves Re-Entry Ablation

Requires an active atmosphere (`setAtmosphereEx` / `setPlanetaryAtmosphere`), and should be paired with `useCompressibleDrag: true` via `setAeroBodyParams` so hypersonic Mach/Re/Knudsen bluff-body drag matches stagnation heating.

```swift
try world.setAeroBodyParams(
	capsule,
	fuselageBluffDragScale: 1.0,
	magnusCoeff: 0.0,
	buoyancyVolumeM3: 0.0,
	useCompressibleDrag: true
)
try world.setBodyThermalAblation(
	capsule,
	enabled: true,
	noseRadiusMeters: 0.5,
	areaM2: 3.0,
	ablationTempK: 1_000.0,
	heatOfAblation: 1.0e6,    // J/kg; > 0 enables mass ablation
	specificHeat: 900.0,      // J/(kg·K)
	emissivity: 0.85,
	minDryMassKg: 10.0
)
let th: BodyThermalState = try world.bodyThermalState(capsule)
// th: surfaceTempK, dynamicPressurePa, heatDoseJM2, totalAblatedKg
```

> **Note:** Includes Tauber-Sutton radiative shock-layer heating automatically above `6 km/s` (`kTauberSuttonEarthRadiativeCoeff = 4.736e8`).

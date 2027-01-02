# Soft Bodies, FEM Solids, Hair, Characters, Vehicles & Ragdolls

> Verbatim Swift 6 API reference for Boil's continuum solvers and actor controllers.
> Sources: [BoilSoftAndActors.swift](../../../swift/Sources/Boil/BoilSoftAndActors.swift), [BoilQueriesAndMetalInterop.swift](../../../swift/Sources/Boil/BoilQueriesAndMetalInterop.swift)
> Exemplars: [ContinuumSoftFemHairExemplar.swift](../../../swift/Sources/BoilExemplars/ContinuumSoftFemHairExemplar.swift), [ActorsRagdollQueriesExemplar.swift](../../../swift/Sources/BoilExemplars/ActorsRagdollQueriesExemplar.swift), [PlanetaryRoverSoilExemplar.swift](../../../swift/Sources/BoilExemplars/PlanetaryRoverSoilExemplar.swift), [SpaceEvaFieldsExemplar.swift](../../../swift/Sources/BoilExemplars/SpaceEvaFieldsExemplar.swift)

---

## XPBD Cloth & Cables

```swift
// horizontalXZ: false => vertical curtain; true => horizontal canopy/sheet
// Set pinTopCorners: false when pinning custom vertices or tethering shrouds
let cloth = try world.createCloth(
	origin: WorldPos.meters(-5.4, 4.5, 0.0),
	nx: 9, nz: 9, spacing: 0.30, totalMass: 2.5,
	pinTopCorners: false, horizontalXZ: false
)
let cable = try world.createCable(
	origin: evaCenter, vertexCount: 12,
	startLocal: .zero, endLocal: Vec3f(x: 2.0, y: 0.4, z: 0.0),
	totalMass: 1.5, stretchCompliance: 1e-5, bendCompliance: 1e-3, tensionOnly: true
)
// Arbitrary mesh / radial canopy (invMass == 0 pins a vertex; optional edgeCompliances & triangleIndices)
let customSoft = try world.createSoftMesh(
	origin: evaCenter,
	vertices: verts,
	invMasses: invMasses,
	edgeIndices: edgePairs,
	edgeCompliances: edgeCompliances,
	triangleIndices: triIndices
)

// Extended custom mesh: per-edge or default tensionOnly + auto dihedral bends (`bendCompliance < 0` disables)
let canopy = try world.createSoftMeshEx(
	origin: evaCenter,
	vertices: verts,
	invMasses: invMasses,
	edgeIndices: edgePairs,
	edgeCompliances: edgeCompliances,
	edgeTensionOnly: edgeTensionFlags, // nil falls back to desc.defaultTensionOnly
	triangleIndices: triIndices,
	desc: SoftMeshDesc(
		bendCompliance: 1e-4, dragCoeff: 1.0, linearDamping: 0.05,
		substeps: 2, iterations: 4, defaultTensionOnly: true
	)
)

// Pass bendCompliance < 0 or stretchCompliance < 0 to preserve heterogeneous per-edge / per-bend compliances
try world.setSoftParams(
	cloth, bendCompliance: 2e-4, stretchCompliance: 1e-5,
	dragCoeff: 0.45, linearDamping: 0.04, substeps: 4, iterations: 4
)
try world.setSoftEdgeRestLengths(canopy, restLengths: allRestLengths)                     // full update
try world.setSoftEdgeRestLengths(canopy, edgeIndices: [0, 2], restLengths: [1.5, 1.8])    // indexed subset
try world.pinSoftVertex(cloth, vertex: 0, body: barBody, localAnchor: .zero, compliance: 0.0)
try world.tetherSoftVertex(
	canopy, vertex: v, body: payload, localAnchor: anchor,
	restLength: 2.95, compliance: 0.0, tensionOnly: true // unilateral parachute shroud
)
try world.setSoftTetherLength(canopy, pinIndex: 0, newRestLength: 2.0)
let removed: UInt32 = try world.detachSoftPins(canopy, from: payload)
// Aggregate (bodyFilter: .invalid) or per-body pin reaction force/torque/impulse/taut telemetry
let rxn: SoftPinReaction = try world.softPinReaction(canopy, bodyFilter: payload)
// rxn: forceN, torqueNm, impulseNs, angularImpulseNms, maxPinForceN, activePinCount, tautPinCount

try world.setSoftVelocity(cloth, velocity: Vec3f(x: 0, y: -1, z: 0))
try world.setSoftVelocities(customSoft, velocities: perVertexVels)
let vels: [Vec3f] = try world.softVelocities(customSoft) // or copySoftVelocities(_:into:)
// Atomic orbital-warp / frame-rebase rigid relocation (preserves handle, pins, torn edges, colors & ignored bodies):
try world.transformSoftBody(
	cloth, oldPivot: oldOrigin, newPivot: newOrigin,
	turnRotation: turnQuat, oldVelocity: oldVel, newVelocity: newVel, spinDelta: spinDelta
)
try world.setSoftVertices(cloth, origin: newOrigin, localPositions: localVerts)
try world.setSoftVertexInvMass(customSoft, vertex: 0, invMass: 0.5) // 0.0 pins, > 0 frees
try world.applySoftImpulse(cloth, vertex: v, impulse: Vec3f(x: 0, y: -55, z: -12))
try world.setSoftAdiabaticGas(cloth, enabled: true, gamma: 1.4, basePressurePa: 0.0, ambientPa: 101_325.0)
try world.setSoftTearStrain(cloth, breakStrain: 0.18)
let torn: UInt32 = world.softTornEdgeCount(cloth)
try world.setSoftWaterBuoyancy(cloth, volumePerKg: 0.0028, waterDrag: 1.2)
try world.setSoftFloor(cloth, enabled: true, floorY: -4.5) // LOCAL to origin.y!
let vCount: UInt32 = try world.softVertexCount(cloth)
try world.setSoftSleeping(cloth, sleeping: false)
let sleeping: Bool = world.isSoftSleeping(cloth)
try world.addSoftIgnoredBody(cloth, body: carrierBody)
try world.clearSoftIgnoredBodies(cloth)
_ = world.destroySoftBody(cloth)
```

> **Gotcha — Local Recentered Coordinates:**
> - `softVertices(sb)` / `copySoftVertices(sb, into:)` return offsets relative to the **live recentered** `try world.softOrigin(sb)` — always fetch `softOrigin` every frame before uploading to Metal 4.
> - `setSoftFloor(sb, enabled: true, floorY: ...)` is **LOCAL to `origin.y`** (for world `y = 0` with `origin.y = 4.5`, pass `floorY: -4.5`).
> - `pinSoftVertex` / `tetherSoftVertex` require dynamic vertices (`invMass > 0`) for two-way rigid-body coupling and reaction telemetry; `invMass == 0` freezes a vertex in soft-body origin space and skips rigid pin constraints.

### Bulk Metal 4 Export & GPU Auto-Offload

```swift
let origin: WorldPos = try world.softOrigin(cloth)
let tris: [UInt32] = try world.softTriangleIndices(cloth)   // topology triangles (static; filter against live edges when tearing!)
let edges: [UInt32] = try world.softEdgeIndices(cloth)      // excludes torn edges automatically!
// When rendering tearing cloth (`setSoftTearStrain`), emit only triangles whose 3 edges all exist
// in `edges` (see `ContinuumSoftFemHairExemplar.filterIntactTriangles`) so torn halves split cleanly instead of stretching across the rip.
// Pre-sized buffer path (avoids an extra FFI count-probe call and array allocation):
var scratch = [BoilVec3f](repeating: BoilVec3f(), count: vertexCount)
let written = try scratch.withUnsafeMutableBufferPointer { buf throws(BoilError) in
	try world.copySoftVertices(cloth, into: buf)
}
```

- **GPU Auto-Offload Conditions** (`SoftBodySim::step` in [soft_body.cpp](../../../src/L5_domains/soft/soft_body.cpp)): triggers only when Metal is ready, `vertex_count >= max(1024, budget.soft_gpu_threshold)`, **and** no volumes, no pins, `pressure_pa == 0`, `!adiabatic_gas`, `!has_water_surface`, `!has_breakable_edges`, and `torn_edges == 0`. Otherwise runs adaptive CPU NEON seamlessly.
- **No persistent GPU domain buffer export for soft cloth:** `domain_stage.cpp` runs CPU soft-soft pair collisions, `resolve_soft_body_rigid_collisions(...)`, and `enforce_floor_cpu()` every substep, so soft cloth stays CPU-synced and is intentionally omitted from `GpuDomainKind`.

---

## FEM Tetrahedral Solids (Hyperelastic & Von Mises Plasticity)

```swift
let fem = try world.createFemBox(
	origin: WorldPos.meters(-10.5, 0.5, 0.0),
	nx: 6, ny: 3, nz: 2,
	halfExtents: Vec3f(x: 1.5, y: 0.5, z: 0.5),
	desc: FemSolidDesc(
		youngsModulusPa: 2.0e6,
		poissonsRatio: 0.30,
		densityKgM3: 2_700.0,
		yieldStressPa: 5.5e4,     // 0.0 => purely hyperelastic (no yielding)
		hardeningModulus: 0.08,   // default 0.1
		damping: 0.04,
		maxPlasticStrain: 0.45,
		substeps: 8,
		hasFloor: true,
		floorY: -0.5,             // LOCAL to origin.y! (0.5 + (-0.5) = world y = 0.0)
		pinMinX: false
	)
)
// Two-way convex rigid-body vs FEM coupling is automatic
try world.applyFemImpulseSphere(fem, localCenter: Vec3f(x: 0, y: 0.35, z: 0), radius: 0.85, impulse: Vec3f(x: 180, y: -420, z: 60))

let fOrigin: WorldPos = try world.femOrigin(fem)
let fVerts: [Vec3f] = try world.femVertices(fem)                     // or copyFemVertices(_:into:)
let fTris: [UInt32] = try world.femSurfaceTriangleIndices(fem)       // eagerly built on creation; or copyFemSurfaceTriangles(_:into:)
let fStats: FemSolidStats = try world.femStats(fem)
// fStats: vertexCount, tetCount, maxPlasticStrain, meanPlasticStrain, elasticEnergyJ
_ = world.destroyFemSolid(fem)
```

> **Gotcha — Local `floorY`:** `FemSolidDesc.floorY` is relative to `origin.y`, matching `setSoftFloor`. A box spawned at `origin.y = 0.5` with `halfExtents.y = 0.5` sits on world `y = 0.0` using `floorY: -0.5`.

---

## Cosserat Strand Hair

```swift
let hair = try world.createHairGrid(
	origin: WorldPos.meters(8.4, 2.66, 0.0),
	strandCount: 25, vertsPerStrand: 10, segmentLength: 0.14, massPerVertex: 0.015
)
try world.setHairHeadCollider(hair, localCenter: Vec3f(x: 0, y: -0.41, z: 0), radius: 0.40)

let hOrigin: WorldPos = try world.hairOrigin(hair)
let hVerts: [Vec3f] = try world.hairVertices(hair)                   // or copyHairVertices(_:into:)
let offsets: [UInt32] = try world.hairStrandOffsets(hair)            // CSR offsets; or copyHairStrandOffsets(_:into:)
_ = world.destroyHair(hair)
```

- Default GPU auto-offload threshold for hair is `2048` vertices (`max(2048, budget.soft_gpu_threshold)`).
- **Direct GPU SoA interop (`GpuDomainKind.hairPositionSoA`):** When GPU hair is active on the shared `MTLDevice`, acquire separate `Float32` SoA position channels via `Metal4DomainGpuBuffer.acquire(from: world, kind: .hairPositionSoA, handle: hair, channel: axis)` (`0` = `pos_x`, `1` = `pos_y`, `2` = `pos_z`, `activeDimX == vertexCount`, `elementFormat == .float32`).

---

## `CharacterVirtual` Controller

```swift
let ch = try world.createCharacter(CharacterDesc(
	position: WorldPos.meters(-8.0, 0.90, -0.35),
	halfHeight: 0.55,          // default 0.6
	radius: 0.32,              // default 0.35
	mass: 75.0,
	maxSlopeRad: 0.8726646,    // 50°
	maxStepHeight: 0.35,
	pushStrength: 120.0,       // default 100.0
	collisionMask: .max,
	up: Vec3f(x: 0, y: 1, z: 0),
	applyGravity: true         // false for zero-G EVA
))
try world.setCharacterVelocity(ch, velocity: Vec3d(x: 0, y: 0, z: 2.4), preserveVertical: true)
try world.jumpCharacter(ch, jumpSpeed: 5.5)
try world.applyCharacterImpulse(ch, impulse: Vec3d(x: 135, y: 38, z: 22))
try world.applyCharacterForce(ch, force: Vec3d(x: 0, y: 0, z: 450))
try world.setCharacterMass(ch, massKg: 82.0)
try world.setCharacterIgnoredBodies(ch, bodies: [heldProp]) // pass [] to clear

let st: CharacterState = try world.characterState(ch)
// st: position, velocity, groundNormal, groundState, supportBody, walkedStairs
let ex: CharacterStateEx = try world.characterStateEx(ch)
// ex adds: groundPoint, groundVelocity, groundMaterial, hardestImpactSpeed, reactionImpulse, zeroG, seated
```

- `setCharacterIgnoredBodies` supports up to 64 unique bodies per character (`CharacterVirtual::kMaxIgnoredBodies = 64u`); pass `[]` to clear.

### `CharacterGroundState` Values

| Value | Case | Note |
| --- | --- | --- |
| `0` | `.onGround` | Supported flat/walkable slope |
| `1` | `.onSteepGround` | Exceeds `maxSlopeRad` |
| `2` | `.notSupported` | Reserved/unsupported |
| `3` | `.inAir` | **Remapped to `3` from internal `2`!** Never hardcode `== 2` |

### Spherical Planets, EVA, Moving Frames & Crouch Sweep

```swift
try world.setCharacterUp(ch, upUnit: radialNormal, useOverride: true) // spherical planets
try world.setCharacterZeroG(ch, zeroG: true)
try world.setCharacterPose(ch, position: WorldPos.meters(0, 2, 0), velocity: .zero)
try world.setCharacterFrame(ch, refBody: platform, seated: false, preserveWorldPose: true)
try world.setCharacterFrameEx(
	ch,
	frame: CharacterFrameDesc(refBody: platform, localPos: Vec3f(x: 1.2, y: 0.5, z: -0.8), attached: true, seated: true),
	preserveWorldPose: false
)
let charFrame: CharacterFrameDesc = try world.characterFrame(ch)
try world.detachCharacterFrame(ch)
let resized: Bool = try world.setCharacterShape(ch, halfHeight: 0.38, radius: 0.30) // headroom sweep check
try world.solveCharacterTether(ch, anchorBody: hub, localAnchor: .zero, maxLength: 5.5, compliance: 0.0, dt: dt)
_ = world.destroyCharacter(ch)
```

> **Gotcha — Crouch Before Spin:** Run `setCharacterShape` headroom checks on a stationary platform before driving fast kinematic frame rotation.
>
> **Note — Framed Character Velocity Convention:** For non-seated framed characters (`attached && !seated`), `characterState(_:).velocity` and `setCharacterVelocity(_:velocity:preserveVertical:)` (both `preserveVertical: false` and `true` / `set_character_horizontal_velocity`) operate in ship-relative velocity (rotated into world axes), whereas `setCharacterPose(_:position:velocity:)` accepts inertial world position and velocity and converts into the attached frame automatically.

---

## `VehicleController` (Wheeled, Tracked & Motorcycle)

`VehicleKind`: `.wheeled = 0`, `.tracked = 1`, `.motorcycle = 2`. **Forward axis is local `+Z`** (front axle at `+Z`, rear axle at `-Z`).

```swift
let vehicle = try world.createVehicleEx(
	kind: .wheeled,
	chassis: chassisBody,
	wheels: wheels,                 // [WheelDesc]: localAttach, suspensionDir(0,-1,0), minLen(0.15), maxLen(0.55),
	                                //   springK(35000), damperC(4500), bumpStopK(120000), wheelRadius(0.35),
	                                //   wheelInertia(1.2), maxSteerRad(0.55), maxBrakeTorque(2500),
	                                //   gripLong(1.2), gripLat(1.2), isDriven(true), isSteerable(false)
	contactWidths: widths,          // optional [Float], count == wheels.count
	isHandbraked: handbrakes,       // optional [Bool]
	steerScales: steerScales,       // optional [Float] (e.g. front 1.0, mid 0.0, rear -0.35)
	maxDriveTorque: 3_400.0,        // default 1800.0 N·m
	enableAckermann: true,
	enableAbs: true,
	bekkerCompactionResistance: 0.08
)
// Basic wrapper: createVehicle(kind:chassis:wheels:maxDriveTorque:)
try world.setVehicleInput(vehicle, input: VehicleInput(throttle: 0.72, brake: 0.0, steer: 0.05, handbrake: 0.0))
let states: [WheelState] = try world.vehicleWheels(vehicle)
// WheelState: grounded, suspensionLen, steerAngleRad, spinAngleRad, suspensionForce, forceLong, forceLat
_ = world.destroyVehicle(vehicle)
```

> **Note — Two-Pass `vehicleWheels` Query:** `vehicleWheels(vehicle)` queries the wheel count first (`max_wheels == 0`) and returns all live `WheelState` entries directly (verified in `BoilWrapperTests`).

---

## 16-Bone Humanoid Ragdoll

```swift
let ragdoll = try world.createHumanoidRagdoll16(
	rootPose: WorldPose(position: WorldPos.meters(7.15, 2.37, 4.15), rotation: tilt),
	layer: 0, mask: .max, selfCollide: false
)
let bones: [Handle] = try world.ragdollBones(ragdoll) // 16 dynamic bone Body Handles
for bone in bones {
	try world.setBodyVelocity(bone, linear: Vec3d(x: 0, y: -0.4, z: -2.4), angular: .zero)
}
_ = world.destroyRagdoll(ragdoll)
```

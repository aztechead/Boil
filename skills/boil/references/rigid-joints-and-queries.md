# Rigid Bodies, Materials, Joints & Spatial Queries

> Verbatim Swift 6 API reference for Boil's rigid-body domain.
> Sources: [Boil.swift](../../../swift/Sources/Boil/Boil.swift), [BoilShapesAndBodies.swift](../../../swift/Sources/Boil/BoilShapesAndBodies.swift), [BoilJoints.swift](../../../swift/Sources/Boil/BoilJoints.swift), [BoilQueriesAndMetalInterop.swift](../../../swift/Sources/Boil/BoilQueriesAndMetalInterop.swift)
> Exemplars: [RigidCcdJointsExemplar.swift](../../../swift/Sources/BoilExemplars/RigidCcdJointsExemplar.swift), [ActorsRagdollQueriesExemplar.swift](../../../swift/Sources/BoilExemplars/ActorsRagdollQueriesExemplar.swift)

---

## Materials & Order-Invariant Combining

```swift
let matId = try world.registerMaterial(MaterialDesc(
	frictionStatic: 0.72,
	frictionKinetic: 0.62,
	restitution: 0.12,
	density: 2400.0,
	hardness: 1.0e5,         // soil/crater yield strength (Pa)
	compaction: 0.2,         // crater/Bekker compaction factor
	angleOfReposeRad: 0.55,  // talus relaxation slope (~31.5°)
	dragCoeff: 0.47
))
try world.setMaterialRollingSpin(materialId: matId, frictionRolling: 0.08, frictionSpin: 0.12)
```

| Property | Default | Pair-Combining Rule (`combine(a, b)`) |
| --- | --- | --- |
| `frictionStatic` | `0.5` | Geometric mean: `sqrt(a * b)` |
| `frictionKinetic` | `0.45` | `min(sqrt(a * b), mu_s)` |
| `restitution` | `0.0` | `max(a, b)` (clamped `[0, 1]` in solver) |
| `frictionRolling` | `0.0` | `max(a, b)` (length-scaled, m; `τ_max = μ_r * λ_n`) |
| `frictionSpin` | `0.0` | `max(a, b)` (length-scaled, m) |
| `density` | `1000.0` | Used for `mass == 0` auto-mass (kg/m³) |
| `hardness` | `1.0e5` | Terrain crater yield (Pa) |
| `compaction` | `0.2` | Soil compaction ratio |
| `angleOfReposeRad` | `0.55` | Terrain talus angle (rad) |
| `dragCoeff` | `0.47` | Reference bluff-body Cd |

> **Determinism:** `combine(a, b)` canonicalizes `if (b < a) swap(a, b)` before reading, so pair order is strictly bit-identical.

---

## Shapes & Decorators (`ShapeKind` 0..17)

| Value | `ShapeKind` | Swift Constructor / Source |
| --- | --- | --- |
| `0` | `.empty` | Internal sentinel (no constructor) |
| `1` | `.sphere` | `createSphereShape(radius: Float)` |
| `2` | `.box` | `createBoxShape(halfExtents: Vec3f, convexRadius: Float = 0.02)` |
| `3` | `.capsule` | `createCapsuleShape(halfHeight: Float, radius: Float)` |
| `4` | `.taperedCapsule` | `createTaperedCapsuleShape(halfHeight: Float, topRadius: Float, bottomRadius: Float)` |
| `5` | `.cylinder` | `createCylinderShape(halfHeight: Float, radius: Float, convexRadius: Float = 0.02)` |
| `6` | `.taperedCylinder` | `createTaperedCylinderShape(halfHeight: Float, topRadius: Float, bottomRadius: Float, convexRadius: Float = 0.02)` |
| `7` | `.triangle` | Internal primitive (no standalone constructor) |
| `8` | `.plane` | `createPlaneShape(normal: Vec3f, constant: Float)` |
| `9` | `.convexHull` | `createConvexHullShape(points: [Vec3f], convexRadius: Float = 0.02)` |
| `10` | `.triangleMesh` | `createMeshShape(vertices: [Vec3f], indices: [UInt32], materialId: UInt32 = 0)` / `createMeshShapeEx(vertices:indices:triangleMaterials:)` |
| `11` | `.compound` | `createCompoundShape(children: [CompoundChildDesc])` / `createCompoundShapeEx(_ children: [CompoundChildExDesc])` |
| `12` | `.heightField` | Created via `createTerrain` / `createTerrainEx` |
| `13` | `.sdfVolume` | Attached via `TerrainDesc(attachSdfLayer: true)` |
| `14` | `.scaled` | `createScaledShape(child: Handle, scale: Vec3f)` (or `CompoundChildDesc.localScale`) |
| `15` | `.transformed` | `createTransformedShape(child: Handle, localPos: Vec3f, localRot: Quatf)` (or `CompoundChildDesc`) |
| `16` | `.offsetCom` | `createOffsetComShape(child: Handle, comOffset: Vec3f)` |
| `17` | `.sphericalTerrain` | Created via `createSphericalTerrain` |

Release unused shapes with `@discardableResult func destroyShape(_ shape: Handle) -> Bool`.

```swift
// Plane equation: dot(normal, p) + constant == 0 (anchor = -normal * constant)
let floor = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)

// Triangle mesh: active-edge & vertex pseudonormals prevent ghost internal-edge bumps
let ramp = try world.createMeshShape(vertices: rampVerts, indices: rampIndices, materialId: matId)
// Per-triangle materials (count == indices.count / 3 when non-nil)
let multiMatRamp = try world.createMeshShapeEx(
	vertices: rampVerts, indices: rampIndices, triangleMaterials: [matA, matB]
)

// Mutable compound: toggle sub-shape collision at runtime without rebuilding
let cmp = try world.createCompoundShape(children: [
	CompoundChildDesc(shape: subBox, localPos: .zero, localRot: .identity, localScale: Vec3f(x: 1, y: 1, z: 1)),
	CompoundChildDesc(shape: subCyl, localPos: Vec3f(x: -0.72, y: 0.18, z: 0)),
])
try world.setCompoundChildEnabled(cmp, childIndex: 1, enabled: false)

// Per-child material & part tag compound (leaf material reported in hits & ContactEvent)
let cmpEx = try world.createCompoundShapeEx([
	CompoundChildExDesc(shape: subBox, localPos: .zero, materialId: matA, partTag: 101),
	CompoundChildExDesc(shape: subCyl, localPos: Vec3f(x: -0.72, y: 0.18, z: 0), materialId: matB, partTag: 202),
])
let decoded: SubShapeDecodeReport = try world.decodeSubShape(cmpEx, subShapeId: hit.subShapeId)
// decoded: childIndex, partTag, materialId

// Offset center of mass (e.g., low-CG rover, roly-poly tumbler) & decorators
let tumbler = try world.createOffsetComShape(child: subBox, comOffset: Vec3f(x: 0.42, y: -0.32, z: 0))
let ellipsoid = try world.createScaledShape(child: sphere, scale: Vec3f(x: 1.8, y: 0.8, z: 1.0))
let shifted = try world.createTransformedShape(child: subBox, localPos: Vec3f(x: 0, y: 0.5, z: 0), localRot: .identity)
```

> **Gotcha — Plane Sign Convention:** `createPlaneShape(normal: (0, 1, 0), constant: -2.0)` puts the plane at `y = +2.0`, NOT `y = -2.0`, because `dot(n, p) + constant = 0`.
> **Gotcha — Mesh Edges:** `createMeshShape` builds packed active-edge flags plus edge and vertex pseudonormals for smooth rolling across coplanar/smooth shared edges; keep triangle winding consistent.

---

## Rigid Bodies (`BodyDesc`, CCD, DOF & Conservation)

### `BodyDesc` Defaults

```swift
public init(
	shape: Handle,
	position: WorldPos = .origin,
	rotation: Quatd = .identity,
	linearVelocity: Vec3d = .zero,
	angularVelocity: Vec3d = .zero,
	frame: Handle = .invalid,
	materialId: UInt32 = 0,
	layer: UInt16 = 0,
	collisionMask: UInt64 = .max,
	motionType: MotionType = .dynamic,       // .static=0, .kinematic=1, .dynamic=2
	motionQuality: MotionQuality = .discrete,// .discrete=0, .linearCast=1 (CCD)
	dofMask: DofMask = .all,                 // 0x3F (bit = 1 => FREE)
	mass: Float = 0,                         // 0 => auto-mass from shape × material.density
	inertiaDiag: Vec3f = .zero,              // .zero => auto-inertia (triangle-inequality clamped)
	linearDamping: Float = 0.05,
	angularDamping: Float = 0.05,
	startActive: Bool = true,
	userData: UInt64 = 0
)
```

### `DofMask` vs `JointDofLockMask` Polarity

| Bit | Mask | `DofMask` (`BodyDesc`) | `JointDofLockMask` (`JointDesc`) |
| --- | --- | --- | --- |
| `0..2` | `.tx`, `.ty`, `.tz` | `1` = **FREE** | `1` = **LOCKED** |
| `3..5` | `.rx`, `.ry`, `.rz` | `1` = **FREE** | `1` = **LOCKED** |
| All | `.all` | `0x3F` (fully free) | `0x3F` (fully locked) |
| Preset | `.plane2D` | `0x23` (`[.tx, .ty, .rz]`) | — (use `.none` = `[]`) |

> **Gotcha — Opposite Bit Polarity:** `DofMask` marks **free** axes; `JointDofLockMask` marks **locked** axes. Mixing them silently freezes or frees the wrong DOFs.

### Core Lifecycle, Batching & Solver Tuning

```swift
// Bulk spawn + broadphase tighten (always call optimizeBroadphase() after bulk adds)
let handles = try world.createBodiesBatch(descs)
world.optimizeBroadphase()

// High-speed CCD cannonball (>100 m/s): linearCast + keep awake
let ball = try world.createBody(BodyDesc(
	shape: ballShape,
	position: WorldPos.meters(0, 1.85, 12.0),
	linearVelocity: Vec3d(x: 0, y: 0.85, z: -120.0),
	motionType: .dynamic,
	motionQuality: .linearCast,
	mass: 16.0
))
try world.setBodyCanSleep(ball, canSleep: false)

// High mass ratio stack/rocket (e.g., 10,000 kg booster + 200 kg upper stage = 50:1)
try world.setBodySolverOverrides(booster, minVelocityIters: 16, minPositionIters: 8, minSubsteps: 4)
try world.setBodySolverOverrides(upperStage, minVelocityIters: 16, minPositionIters: 8, minSubsteps: 4)

// Full symmetric 3×3 inertia tensor (or atomic mass + 3×3 inertia via setBodyMassPropsEx) & gyroscope internal angular momentum
try world.setBodyMassPropsEx(
	body, newMass: 900.0, comShiftLocal: .zero,
	ixx: 450, iyy: 400, izz: 350, ixy: 25, ixz: -10, iyz: 15,
	mode: .galileanFuelBurn
)
try world.setBodyInertiaTensor3x3(body, ixx: 4, iyy: 8, izz: 6, ixy: 0.5, ixz: 0, iyz: -0.2)
try world.setBodyInternalAngularMomentum(gyro, localL: Vec3d(x: 0, y: 120.0, z: 0))
let localL: Vec3d = try world.bodyInternalAngularMomentum(gyro)

// Mass props, shape mass props & interstellar world bounds readback (SymMat3f: xx, yy, zz, xy, xz, yz)
let bMass: BodyMassPropsReport = try world.bodyMassProps(body)      // mass (f64), invMass (f64), inertiaDiag, inertiaRot, worldInertiaSym6
let sMass: ShapeMassPropsReport = try world.computeShapeMassProps(boxShape, densityKgM3: 1_000.0) // mass, centerOfMass, inertia
let bounds: WorldBounds = try world.bodyBounds(body)                // min (WorldPos), max (WorldPos), valid
```

- **FP64 micro-flow mass precision:** `BodyStore::m_inv_mass` is stored in FP64 (`double`), so tiny per-step `ejectBodyMass` / `captureBodyMass` increments (e.g., `4.45e-8 kg` per step on a `1,000 kg` tank) accumulate without FP32 cancellation; inspect live values via `bodyMassProps(_:)` (`mass` and `invMass` in `Double`).

- **State, lifecycle & filtering:** `isBodyAlive(_:)`, `bodyPose`, `setBodyPose(_:pose:activate:)`, `bodyVelocity`, `setBodyVelocity(_:linear:angular:activate:)`, `applyForce`, `applyForceAtOffset(_:forceWorld:localOffset:)`, `applyTorque`, `applyImpulse`, `applyImpulseAtOffset`, `setBodyMotionType(_:motionType:massIfDynamic:inertiaIfDynamic:)`, `setBodyShape`, `setBodyActive`, `isBodyActive`, `setBodyCanSleep`, `setBodyIsSensor(_:isSensor:)`, `setBodyCollisionGroup(_:group:subgroup:)`, `configureCollisionGroup(_:enableSubgroups:)`, `setCollisionGroupPair(_:subgroupA:subgroupB:collide:)`, `setCollisionGroupIgnoreSubgroup(_:subgroup:ignored:)`, `releaseCollisionGroup(_:)`, `setBodyDofMask`, `destroyBody`, `destroyBodiesBatch(_:quietNoWake:) -> UInt32`.
  - **Force-at-offset vs mass-packet rule:** Use `applyForceAtOffset(_:forceWorld:localOffset:)` for continuous open-duct forces (air-breathing engine inlet ram & nozzle thrust, powered rotor thrust, thruster plumes) while subtracting **only consumed onboard fuel** via `setBodyMassPropsEx(..., mode: .galileanFuelBurn)` — reserve `captureBodyMass` / `ejectBodyMass` strictly for discrete solid mass accretion/ejection (rockets, debris capture, payload drop). See [terrain-and-fluids.md](terrain-and-fluids.md#first-principles-atmospheric-flight-air-breathing-engines--powered-rotors).
  - **Collision group & subgroup filtering:** By default, any two bodies sharing the same **non-zero `group`** do **not** collide (`setBodyCollisionGroup` invalidates manifolds, syncs bounds, and optimizes broadphase). To enable selective intra-group collisions (e.g., articulated craft parts, ragdoll limbs, multi-stage vehicles), call `configureCollisionGroup(_:enableSubgroups: true)` and configure rules via `setCollisionGroupPair(_:subgroupA:subgroupB:collide:)` and `setCollisionGroupIgnoreSubgroup(_:subgroup:ignored:)`; call `releaseCollisionGroup(_:)` to tear down a group's filter table. Inside a configured `CollisionGroupFilter` group, **`sub_a == sub_b` always skips collision** (and `setCollisionGroupPair(group, a, a, true)` is a no-op), matching welded same-rigid-member exclusion. Subgroup pair and ignore filters are **enforced across both broadphase and CCD**.
- **Auto-Mass:** When `motionType == .dynamic && mass == 0`, Boil computes `mass` from shape volume × `material.density` (fallback `1.0 kg` if degenerate). When `inertiaDiag == .zero`, it derives principal inertia and clamps `ix <= iy + iz` (etc.).
- **Sleep Rule:** Dynamic bodies driven by joints, fields, motors, projectiles, or test probes should call `try world.setBodyCanSleep(h, canSleep: false)` immediately after creation so they never stall mid-motion.

### Momentum-Conserving Mass Mutations

| Method | Signature & Exact Behavior |
| --- | --- |
| `setBodyMassPropsEx` | `(_ body: Handle, newMass: Float, comShiftLocal: Vec3d = .zero, ixx: Float, iyy: Float, izz: Float, ixy: Float = 0, ixz: Float = 0, iyz: Float = 0, mode: MassUpdateMode = .galileanFuelBurn)` |
| `setBodyMassPropsConserving` | `(_ body: Handle, newMass: Float, newInertiaDiag: Vec3f, comShiftLocal: Vec3d = .zero)` |
| `ejectBodyMass` | `(_ body: Handle, massKg: Double, localOffset: Vec3d, exhaustVelocityWorld: Vec3d)` |
| `captureBodyMass` | `(_ body: Handle, massKg: Double, localOffset: Vec3d, packetVelocityWorld: Vec3d)` |
| `splitBodyConserving` | `(_ parent: Handle, massFractionA: Double, localOffsetA: Vec3d, separationImpulseWorld: Vec3d, shapeA: Handle, shapeB: Handle) -> (childA: Handle, childB: Handle)` |
| `weldBodiesConserving` | `(bodyA: Handle, bodyB: Handle, weldedShape: Handle)` |

> **Gotcha — `setBodyMassPropsEx` (`MassUpdateMode`) vs Legacy `setBodyMassPropsConserving`:**
> - **`.galileanFuelBurn` (`0`, default):** Atomic full symmetric 3×3 inertia update with Galilean velocity transfer `v1 = v0 + ω0 × r_shift` (continuous at `r_shift == 0`, **zero phantom thrust**). Use for onboard fuel burn and tank drainage.
> - **`.galileanConserveAngular` (`1`):** Galilean linear velocity (`v1 = v0 + ω0 × r_shift`, zero phantom thrust) while conserving angular momentum `L0 = I0·ω0` → `ω1 = I1⁻¹·L0`. Use for folding wings, retracting landing gear, or internal ballast shifts.
> - **`.conserveLinearAndAngular` (`2`) / legacy `setBodyMassPropsConserving`:** Matches legacy branch behavior — when `comShiftLocal == .zero`, scales linear velocity `v1 = v0 * (m0 / m1)` to conserve `p = m·v` (which creates phantom thrust if used for fuel burn!); when `comShiftLocal != .zero`, transfers `v1 = v0 + ω0 × r_shift` and shifts position by `r_shift`. Both conserve `L` and reset internal inertia rotation to identity.

> **Gotcha — `splitBodyConserving` Joint Order:** Always call `_ = world.destroyJoint(interstageJoint)` **before** calling `splitBodyConserving(parent, ...)` (see [AeroRocketThermalExemplar.swift](../../../swift/Sources/BoilExemplars/AeroRocketThermalExemplar.swift)).

### Contact Draining & Broadphase

```swift
// Pass explicit maxEvents to bound allocation and avoid an extra count-probe FFI call (nil drains all pending events via two-pass probe)
let events: [ContactEvent] = try world.drainContacts(maxEvents: 512)
// ContactEvent: bodyA, bodyB, subShapeA, subShapeB, materialA, materialB,
//   worldPoint (WorldPos), worldNormal (Vec3f), normalImpulse, tangentImpulse,
//   dissipatedEnergyJ, penetrationDepth, closingSpeed, isSensor, isNew
let eventsEx: [ContactEventEx] = try world.drainContactsEx(maxEvents: nil)
// ContactEventEx: base (ContactEvent), impulseVec (Vec3f), postClosingSpeed (Float)
world.optimizeBroadphase()
```

---

## All 12 Joint Archetypes (`JointKind` 0..11)

`JointMotorMode`: `.off = 0`, `.velocity = 1`, `.position = 2`.

| `JointKind` | ID | Key `JointDesc` Fields | Notes / Defaults |
| --- | --- | --- | --- |
| `.fixed` | `0` | `localPosA/B`, `refRelRot`, `breakForce`, `breakTorque` | `breakForce/Torque` default `1e30` (unbreakable) |
| `.point` | `1` | `localPosA/B` (or `worldAnchor` + `hasWorldAnchor: true`) | Ball-and-socket 3-DOF pivot |
| `.distance` | `2` | `localPosA/B`, `minLimit`, `maxLimit`, `frequencyHz`, `dampingRatio` | Set `minLimit == maxLimit` for bilateral rod |
| `.hinge` | `3` | `localPosA/B`, `localAxisA/B`, `localNormalA/B`, `hasLimits`, `minLimit`, `maxLimit`, `motor*` | Angle limits in rad; `motorTarget` rad/s or rad |
| `.slider` | `4` | `localAxisA/B`, `localNormalA/B`, `hasLimits`, `minLimit`, `maxLimit`, `frequencyHz`, `dampingRatio` | Linear limits in m; spring-damper supported |
| `.cone` | `5` | `localPosA/B`, `localAxisA/B`, `maxLimit`, `hasLimits: true` | Swing half-angle limit (rad) |
| `.swingTwist` | `6` | `localPosA/B`, `localAxisA/B`, `localNormalA/B`, `minLimit`, `maxLimit`, `twistMin`, `twistMax`, `hasLimits: true` | Gimbal cone (`min/max`) + twist (`twistMin/Max`) |
| `.sixDof` | `7` | `dofLockedMask` (bit=1 LOCKED), `setJointDofMotor(dofIndex: 0..5, ...)` | Indices `0..2`=TX/TY/TZ, `3..5`=RX/RY/RZ |
| `.gear` | `8` | `bodyA` (driver), `bodyB` (driven), `localAxisA/B`, `ratio` | **Requires dynamic `bodyA` + motorized hinge!** |
| `.rackAndPinion` | `9` | `bodyA` (rack), `bodyB` (pinion), `localAxisA/B`, `ratio` | `ratio` = pinion pitch radius (m/rad) |
| `.pulley` | `10` | `bodyA`, `bodyB`, `fixedPointA`, `fixedPointB`, `hasFixedPoints: true`, `maxLimit`, `ratio` | Total rope length `lA + ratio*lB <= maxLimit` |
| `.path` | `11` | `bodyA` (frame), `bodyB` (follower), `localAxisA`, `pathP0`, `pathP1`, `pathIsArc` | `pathIsArc: true` traces circular arc around `pathP0` |

> **Gotcha — `Gear` Dynamic Driver:** For `.gear`, attach a velocity-motorized `.hinge` on a **dynamic** `bodyA` (and a free `.hinge` on dynamic `bodyB`) instead of making `bodyA` kinematic. See [RigidCcdJointsExemplar.swift](../../../swift/Sources/BoilExemplars/RigidCcdJointsExemplar.swift).

### Joint Runtime Controls & Telemetry

```swift
try world.setJointEnabled(j, enabled: false)                // query: world.isJointEnabled(j)
try world.setJointMotor(j, mode: .velocity, target: 6.0, maxEffort: 240.0)
try world.setJointDofMotor(j6, dofIndex: 4, mode: .velocity, target: 3.5, maxEffort: 120.0, kp: 0, kd: 0)
try world.setJointLimits(slider, hasLimits: true, minLimit: -1.8, maxLimit: 1.8)
try world.setJointFatigueYield(j, fatigueThresholdN: 1_200.0, fatigueDecayRate: 0.25, yieldForceN: 2_500.0)
try world.setJointCollideConnected(j, collideConnected: false)
// Six-DOF per-axis limits: accepts either a 6-tuple or a 6-element [Float] array
try world.setJointSixDofLimits(
	j6,
	dofLimitedMask: [.tx, .ry],
	dofMin: (-0.5, 0, 0, 0, -0.8, 0),
	dofMax: (0.5, 0, 0, 0, 0.8, 0)
)
try world.rebindJoint(j, newA: hubB, newLocalPosA: .zero, newB: carriage, newLocalPosB: .zero, preserveWarmStart: true)
try world.rebindJointEx(
	j,
	newA: hubB, newLocalPosA: .zero, newLocalAxisA: Vec3f(x: 0, y: 0, z: 1), newLocalNormalA: Vec3f(x: 1, y: 0, z: 0),
	newB: carriage, newLocalPosB: .zero, newLocalAxisB: Vec3f(x: 0, y: 0, z: 1), newLocalNormalB: Vec3f(x: 1, y: 0, z: 0),
	newRefRelRot: .identity, preserveWarmStart: true
)

let broken: Bool = world.isJointBroken(j)
let rx: JointReaction = try world.jointReaction(j)          // linearImpulse, angularImpulse
let ex: JointReactionEx = try world.jointReactionEx(j)      // + motorWorkJoules, positiveMotorWorkJoules,
                                                            //   linearImpulseVec, angularImpulseVec,
                                                            //   peakSubstepImpulse, overloadFraction,
                                                            //   yieldWorkJoules, solved
let dofTel: JointDofMotorTelemetry = try world.jointDofMotorTelemetry(j6)
// dofTel: impulse, workJoules, positiveWorkJoules, impulseSqOverDt ([Float] x6: Tx,Ty,Tz,Rx,Ry,Rz), solved
_ = world.destroyJoint(j)                                   // live total: world.jointCount
```

---

## Lock-Free Spatial Queries

All spatial queries take `WorldPos` directly (full interstellar precision, safe concurrently with read-only stepping views). `QueryFilter.includeSensors` (default `true` in C++, `boil_query_filter_default()`, and Swift) is **honored uniformly across ALL C++ & C11/Swift queries** via `QueryEngine::passes_filter` — setting `includeSensors: false` skips sensor bodies in `rayCast`, `rayCastAll`, `overlapSphereDetailed`, `overlapCapsule`, `shapeCastCapsule(filter:)`, and `closestPoint(filter:)`.

```swift
let filter = QueryFilter(
	layerMask: .max,
	ignoreBody: .invalid,
	includeStatic: true,
	includeKinematic: true,
	includeDynamic: true,
	includeSensors: false
)

let ray: RayHit = try world.rayCast(
	origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0
)
let filteredRay: RayHit = try world.rayCast(
	origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0, filter: filter
)
let allHits: [RayHit] = try world.rayCastAll(
	origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0, filter: filter, maxHits: nil
)
let culledRay: RayHit = try world.rayCastEx(
	origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0, filter: filter, cullBackfaces: true
)
let culledAll: [RayHit] = try world.rayCastAllEx(
	origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0, filter: filter, cullBackfaces: true, maxHits: nil
)
let shapeRay: RayHit = try world.queryShapeRay(
	shape: meshShape, pose: pose, origin: origin, direction: Vec3d(x: 0, y: 0, z: 1), maxDistance: 50.0, cullBackfaces: true
)
let shapeDist: ShapeDistanceHit = try world.queryShapesDistance(
	shapeA: shapeA, poseA: poseA, shapeB: shapeB, poseB: poseB, maxDistance: 10.0
)
let bodyDist: ShapeDistanceHit = try world.queryBodiesDistance(bodyA: bodyA, bodyB: bodyB, maxDistance: 10.0)

let sweep: RayHit = try world.shapeCastCapsule(
	origin: start, rotation: .identity,
	halfHeight: 0.42, radius: 0.28,
	displacement: Vec3d(x: 0, y: 0, z: 8.0),
	ignoreBody: .invalid
)
let filteredSweep: RayHit = try world.shapeCastCapsule(
	origin: start, rotation: .identity,
	halfHeight: 0.42, radius: 0.28,
	displacement: Vec3d(x: 0, y: 0, z: 8.0),
	filter: filter
)

let hits: [Handle] = world.overlapSphere(center: pos, radius: 2.0, maxBodies: 256)
let detailedHits: [OverlapHit] = try world.overlapSphereDetailed(
	center: pos, radius: 2.0, filter: filter, maxHits: nil
)
let capsuleHits: [OverlapHit] = try world.overlapCapsule(
	pointA: pos, pointB: pos.translated(by: SIMD3<Double>(0, 2, 0)), radius: 0.5, filter: filter, maxHits: nil
)

let nearest: OverlapHit? = try world.closestPoint(
	probe: probePos, maxRadius: 10.0, ignoreBody: .invalid
)
let filteredNearest: OverlapHit? = try world.closestPoint(
	probe: probePos, maxRadius: 10.0, filter: filter
)
```

| Type | Fields |
| --- | --- |
| `RayHit` | `hit: Bool`, `distance: Double`, `body: Handle`, `subShapeId: UInt64`, `materialId: UInt32`, `point: WorldPos`, `normal: Vec3f` |
| `OverlapHit` | `body: Handle`, `subShape: UInt64`, `materialId: UInt32`, `point: WorldPos`, `normal: Vec3f`, `penetration: Float` |
| `ShapeDistanceHit` | `valid: Bool`, `overlapping: Bool`, `signedDistance: Double`, `pointA: WorldPos`, `pointB: WorldPos`, `normal: Vec3f`, `subShapeA/B: UInt64`, `materialA/B: UInt32` |

---
name: boil
description: Integrate and maximize the Boil Apple Silicon physics engine in Swift 6 + Metal 4+ macOS/iOS apps, or modify Boil's C++20/C11/Metal 4 codebase. Use for BoilWorld, WorldPos, BoilMetal4, MTL4 physics rendering, deformable terrain, fluids, soft/FEM/hair, space/orbital physics, actors, or Boil architecture/CI invariants.
---

# Boil — Apple Silicon Physics Engine Skill (Swift 6 + Metal 4+)

> **Read these rules first:**
> 1. **No upfront dump.** Do NOT read all `references/*.md` files up front. Stay here, follow the routing table to the single reference file or exemplar matching your task, and grep headings (`##`) when stuck.
> 2. **Metal 4+ ONLY.** `Package.swift` sets the floor to **macOS 15+ / iOS 18+** so `Boil` + `BoilC` link natively from macOS 15+ / iOS 18+ packages (e.g. Driftfall `next`), while `BoilMetal4`, `BoilExemplars`, and `BoilShowcaseApp` require **`@available(macOS 26.0, iOS 26.0, *)`** and `device.supportsFamily(.metal4)`. Use `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4Compiler`, `MTL4RenderCommandEncoder`, `MTL4ComputeCommandEncoder`, and `MTLResidencySet`. Never emit legacy Metal 3 `MTLCommandQueue`, `setVertexBuffer`, or `MTKView` paths.
> 3. **Inner loop:** `./tools/build_xcframework.sh` *(only when C++/C11 ABI changes)* → `swift build -Xswiftc -warnings-as-errors` → `METAL_DEVICE_WRAPPER_TYPE=1 swift test` → `swift run BoilShowcaseApp --headless` *(CMake uses `.build/cmake-release`, never `.build/release`, which collides with SwiftPM)*.

## Canonical 10/10 Integration Architecture (Obvious Default)

1. **Link `Boil` (Swift 6 over `BoilC` XCFramework, 283/283 C11 ABI v2: 194 core + 81 parity + 8 GPU interop)** — never use Swift/C++ interop. Treat `BoilMetal4` as your copy-from Metal 4 blueprint while building your app's own Metal 4 renderer.
2. **ProMotion 60–120 Hz loop:** Confine a single-owner `BoilWorld` to `@MainActor` (or a dedicated actor) driven by `FixedTimestepClock(fixedDt: preferredDt)` (clamped `CACurrentMediaTime()` accumulator) + `PoseInterpolator` (default `teleportSnapDistance: .greatestFiniteMagnitude` for `7,500 m/s` aerospace/orbital craft; opt into `8.0` for ground games; capture only final 2 substeps `if i >= tick.stepsToRun - 2` on catch-up spikes).
3. **Direct zero-alloc UMA staging:** Write 80-byte floating-origin `BoilBodyRenderInstance` records directly into triple-buffered `MTLStorageModeShared` `MTLBuffer.contents()`, triple-buffer dynamic grid buffers, and defer residency retirement via `MTLSharedEvent` (`retireBuffer` / `retireTexture` / `reclaimRetiredResources`).
4. **Honest GPU sync boundary:** Keep `world.step()` **synchronous by default** for `< 10k` rigids & general scenes. Opt into **bidirectional `MTLSharedEvent` GPU-to-GPU handoff** (`Metal4DeviceContext(world:)`, `setAsyncGpuStep(true)`, `Metal4DomainGpuBuffer.acquire`, `renderQueue.waitForEvent(boilSyncEvent, value:)` + reverse `setGpuReadFence`) **only** when shading directly from GPU-resident **3D FP16 water (`vel`/`pressure`), 3D air wake (`vel`), or GPU hair (`pos_x/y/z`)**.
5. **Shipping Apple Silicon hygiene:** Both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `tools/build_xcframework.sh` default to portable `apple-m1` (M1–M5 / A14–A20 with runtime WFxT/SME2 probes — prevents `SIGILL` on older chips; use `apple-m5` only for single-machine local benchmarks). `BoilMetallibLocator` lives directly in `Boil` and checks `Bundle.main` first; embed the slice-matched `boil.metallib`, check `try world.gpuStatus().libraryLoaded`, set `CADisableMinimumFrameDurationOnPhone = true` on iPhone, set `gpuRenderActive = true` while rendering, and govern `PowerProfile` via `Metal4PowerCoordinator`.

## Write this / Not

| Write this | Not | Why |
| :--- | :--- | :--- |
| `Metal4DeviceContext(world: world, label: "MyApp")` | `Metal4DeviceContext(label:)` when using GPU interop | Guarantees renderer shares Boil's exact `MTLDevice` for `MTLSharedEvent` handoff |
| `FixedTimestepClock` + `PoseInterpolator()` (opt-in `teleportSnapDistance: 8.0` for ground) | Raw `world.step(dt:)` or low default snap distance on orbital craft | Prevents spiral-of-death & snapping `7,500 m/s` craft; capture `if i >= tick.stepsToRun - 2` |
| `world.step()` synchronous default; `setAsyncGpuStep(true)` + `setGpuReadFence` only for direct 3D GPU reads | Enabling `asyncGpuStep` globally or without reverse read fence | Avoids overwriting in-flight GPU buffers and pointless fence overhead on CPU-staged scenes |
| `WorldPos` + `pos.relativeOffset(from: cam.origin)` (`SIMD3<Float>`) | `pos.toSIMD3Double()` cast to `SIMD3<Float>` | Subtracting `int64` 4,096 m cells first keeps sub-mm precision at `10¹⁵ m` |
| `world.snapshotRenderInstances(cameraOrigin:activeOnly:into: buf)` into `MTLBuffer.contents()` | Allocating `[BoilBodyRenderInstance]` arrays per frame | Zero-copy unified memory into triple-buffered `MTLStorageModeShared` |
| `MTL4ArgumentTable.setAddress(buf.gpuAddress, index:)` + `ctx.commitResidencyIfNeeded()` + `cb.useResidencySet(ctx.residencySet)` | `enc.setVertexBuffer(_:offset:index:)` / forgetting `commitResidencyIfNeeded()` | Batched Metal 4 residency & bind model; `beginCommandBuffer` resets per-CB sets |
| `cb.makeRenderCommandEncoder(descriptor: rpd, options: [])` + `blendingState = .enabled` | Omitting `options:` or setting `depthAttachmentPixelFormat` / `isBlendingEnabled` | Metal 4 render encoder requires `options:` and dropped PSO depth format |
| `ctx.attachLayerResidencySet(layer)` then `waitForDrawable` → `commit` → `signalDrawable` → `present` | Calling `commit` / `present` without `layer.residencySet` or out of order | Prevents black/torn frames and respects the 32-residency-set queue cap |
| `CAMetalLayer` + weak-proxy `CADisplayLink` (`NSViewRepresentable` / `UIViewRepresentable`) | `MTKView` | Pure Metal 4+ drawable control & ProMotion `60...120` Hz pacing |
| `ctx.retireBuffer(old, afterEventValue: ctx.frameIndex)` + `reclaimRetiredResources()` | Calling `releaseBuffer` immediately while GPU frames are in flight | Prevents premature residency eviction on triple-buffered rings |
| `Metal4PowerCoordinator.apply(to: world, gpuRenderActive: true, preferredProfile: p)` | Leaving `gpuRenderActive: false` while rendering, or forcing `.performance` on iOS | Unlocks warm-rail GPU thresholds and respects thermal/Low Power Mode |
| Gate `createWater(..., enable3DGPU:)` on `allows3DGpuWater(for:)` + non-nil `metallibPath` | Allocating 3D Eulerian water under `.batterySaver` / `.cpuOnly` | Falls back cleanly to ultra-low-power 2.5D shallow water |
| `try world.setBodyCanSleep(body, canSleep: false)` on orbital, aero, buoyant, or force-driven bodies | Relying on default sleep on coasting/hovered bodies | Bodies near zero speed sleep and ignore external field updates |
| `softOrigin`/`femOrigin`/`hairOrigin` + local vertices; `floorY: -Float(origin.localY)` | Passing local vertices as world coords or world `y` as `floorY` | Soft, FEM, and hair coords and floors are local to their live origin |
| `world.optimizeBroadphase()` after bulk spawns; `destroyJoint` **before** `splitBodyConserving` | Stepping unsorted bulk inserts or splitting with live joints | Tightens TLAS/BLAS and prevents stale joint bindings |
| `DofMask` (`1` = **FREE**) vs `JointDofLockMask` (`1` = **LOCKED**); `.inAir` (`rawValue == 3`) | Treating both masks identically or hardcoding `0`/`2` for airborne | Avoids inverted axis locks and misclassified ground state |
| Vehicle chassis facing local **`+Z`**; `.linkedLibrary("c++")`; `Boil.BoilMetallibLocator.locate()` | `-Z` chassis, missing `libc++`, or hardcoded `.build/release/boil.metallib` | Correct steering, static `libboil.a` link, and `Bundle.main`-first metallib loading |
| `bodyDesc.userData = (UInt64(r) << 16) \| (UInt64(g) << 8) \| UInt64(b)` | Forking `Metal4ShaderSource` per body material | Built-in shader reads packed 24-bit sRGB tint from `BoilBodyRenderInstance` |

## Quick Start (SwiftPM + Metal 4+)

`Package.swift` sets the floor to `.macOS(.v15)` / `.iOS(.v18)` with `swiftLanguageModes: [.v6]` and `.linkedLibrary("c++")` on targets linking `Boil`/`BoilC` (so macOS 15+ / iOS 18+ apps like Driftfall `next` link `Boil` directly without manifest conflicts), while pure Metal 4+ renderer/interop/app types are gated with `@available(macOS 26.0, iOS 26.0, *)`. Minimal canonical single-owner simulation + Metal 4+ render tick:

```swift
let world = try BoilWorld(desc: WorldDesc(
	powerProfile: Metal4PowerCoordinator.recommendedProfile(),
	gpuRenderActive: true,
	metallibPath: BoilMetallibLocator.locate()
))
let context = try Metal4DeviceContext(world: world, label: "MyApp")
let renderer = try Metal4SceneRenderer(context: context)
let clock = FixedTimestepClock(fixedDt: 1.0 / 120.0)
let interpolator = PoseInterpolator()
let camera = FloatingOriginCamera(distance: 14)

let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
_ = try world.createBody(BodyDesc(shape: box, position: .meters(0, 4, 0), userData: 0xE07A48))
world.optimizeBroadphase()
try interpolator.captureInitial(world: world, cameraOrigin: camera.origin)

let tick = clock.advance(nowSeconds: CACurrentMediaTime())
for i in 0..<tick.stepsToRun {
	try world.step(dt: clock.fixedDt, substeps: 1)
	if i >= tick.stepsToRun - 2 {
		try interpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
	}
}
var frame = Metal4FrameDescriptor(camera: camera)
frame.interpolationAlpha = tick.interpolationAlpha
try renderer.renderToLayer(metalLayer, world: world, frame: frame, poseInterpolator: interpolator)
```

## Execution Mode & Power Selection

| Workload | `PowerProfile` | `gpuRenderActive` | Runtime Path |
| :--- | :--- | :---: | :--- |
| Indie / mobile (`< 1,000` rigids, craters, 2.5D water) | `.balanced` | `true` if rendering | CPU NEON (GPU asleep `~2 mW` below offload thresholds) |
| Rich AAA + `64³` FP16 water/air + cloth (warm render rail) | `.balanced` | `true` | Hybrid CPU + deferred Metal 4 compute batch (fits 12–36 MB SLC) |
| Heavy burst (`100k+` rigids / `128×64×128` water, macOS/plugged-in) | `.performance` | `true` | Dual-pool P/E fanout + `6k` rigid / `3k` soft GPU thresholds (`Nominal`) |
| Headless server / test / Low Power Mode / `.serious` thermal | `.batterySaver` / `.cpuOnly` | `false` | Thresholds doubled (or GPU disabled); 2.5D shallow water fallback |

## Core API Surface Cheat Sheet (283/283 C11 ABI v2)

All methods live on single-owner `BoilWorld` (throwing methods use typed `throws(BoilError)`); `BoilMetallibLocator` lives directly in `Boil` (checks `Bundle.main` first!):

- **Lifecycle & GPU interop:** `init(desc:)`, `step(dt:substeps:)`, `stepCount`, `setPowerProfile(_:)`, `setGpuRenderActive(_:)`, `optimizeBroadphase()`, `telemetry()`, `gpuStatus()`, `gpuDeviceInfo()`, `metalDeviceRawPointer()`, `setAsyncGpuStep(_:)`, `isAsyncGpuStepEnabled`, `waitGpuIdle()`, `gpuSyncEvent()`, `setGpuReadFence(sharedEventRaw:value:)`, `acquireDomainGpuBuffer(kind:handle:channel:)`, `releaseNativeGpuObject(_:)`, `drainContacts(maxEvents:)`, `drainContactsEx(maxEvents:)`, `exportCheckpoint()`, `importCheckpoint(_:)`, `stateHash`.
- **Shapes & rigid bodies:** `createSphereShape`, `createBoxShape`, `createCapsuleShape`, `createTaperedCapsuleShape`, `createCylinderShape`, `createTaperedCylinderShape`, `createPlaneShape`, `createConvexHullShape`, `createMeshShape`, `createMeshShapeEx`, `createCompoundShape`, `createCompoundShapeEx`, `decodeSubShape`, `createOffsetComShape`, `createScaledShape`, `createTransformedShape`, `computeShapeMassProps`, `registerMaterial`, `createBody`, `createBodiesBatch`, `destroyBodiesBatch`, `isBodyAlive`, `bodyMassProps`, `bodyBounds`, `applyForceAtOffset`, `setBodyCanSleep`, `setBodyIsSensor`, `setBodyCollisionGroup`, `configureCollisionGroup`, `setCollisionGroupPair`, `setCollisionGroupIgnoreSubgroup`, `releaseCollisionGroup`, `setBodyDofMask`, `setBodySolverOverrides`, `setBodyMassPropsEx`, `splitBodyConserving`, `weldBodiesConserving`, `ejectBodyMass`, `captureBodyMass`, `setBodyThermalAblation`.
- **Joints (12 kinds):** `createJoint`, `destroyJoint`, `isJointBroken`, `jointReaction`, `jointReactionEx`, `jointDofMotorTelemetry`, `setJointEnabled`, `setJointMotor`, `setJointDofMotor`, `setJointLimits`, `setJointFatigueYield`, `setJointCollideConnected`, `setJointSixDofLimits`, `rebindJoint`, `rebindJointEx` — kinds: `fixed`, `point`, `distance`, `hinge`, `slider`, `cone`, `swingTwist`, `sixDof`, `gear`, `rackAndPinion`, `pulley`, `path`.
- **Space, frames & fields:** `setUniformGravity`, `addGravitySource`, `addGravitySourceEx`, `setGravitySourceActive`, `setGravitySourceCenter`, `sampleGravity`, `createFrame`, `destroyFrame`, `reparentFrame`, `frameWorldState`, `setFrameKinematics`, `freezeToOrbitalRails`, `thawFromOrbitalRails`, `computeOrbitalElements`, `setRelativity`, `setEmBody`, `addEmFieldRegion`, `sampleEmField`, `setThermalBody`, `addThermalStar`, `addThermalOccluder`, `addThermalLink`, `thermalTemperature`, `isInEclipse`.
- **Terrain, water & air:** `createTerrain`, `createTerrainEx`, `applyTerrainCrater`, `carveTerrainTunnel`, `relaxTerrainTalus`, `applyTerrainLevelPad`, `carveTerrainRut`, `evaluatePlumeScour`, `exportTerrainEditLog`, `replayTerrainEditLog`, `createSphericalTerrain`, `applySphericalTerrainCrater`, `createWater`, `createWaterEx`, `sampleWater`, `sampleWaterEx`, `setWaterAutoAddedMass`, `addHydroSurface`, `setHydroSurfaceDeflection`, `setBodyBuoyancyParams`, `bodySubmergedVolume`, `setPlanetaryAtmosphere`, `updatePlanetaryAtmosphere`, `bindAtmosphereFrame`, `setAtmosphereEx`, `setAtmosphereGasAndGusts`, `setAirWakeOrigin`, `injectAirWakeImpulse`, `injectAirWakeMomentum`, `sampleAir`, `sampleAirEx`, `addAeroSurface`, `addAeroSurfaceEx`, `setAeroSurface`, `deactivateAeroSurface`, `evaluateWakeOcclusion`.
- **Soft, FEM, hair & actors:** `createCloth`, `createCable`, `createSoftMesh`, `createSoftMeshEx`, `setSoftEdgeRestLengths`, `softPinReaction`, `softVertexCount`, `setSoftSleeping`, `isSoftSleeping`, `addSoftIgnoredBody`, `clearSoftIgnoredBodies`, `setSoftVertexInvMass`, `softVelocities`, `copySoftVelocities`, `setSoftVelocities`, `transformSoftBody`, `setSoftVertices`, `setSoftFloor`, `pinSoftVertex`, `tetherSoftVertex`, `setSoftWaterBuoyancy`, `softOrigin`, `softVertices`, `createFemBox`, `femOrigin`, `femVertices`, `femStats`, `createHairGrid`, `setHairHeadCollider`, `hairOrigin`, `hairVertices`, `createCharacter`, `applyCharacterForce`, `setCharacterMass`, `setCharacterIgnoredBodies`, `setCharacterPose`, `setCharacterFrameEx`, `characterFrame`, `characterState`, `characterStateEx`, `setCharacterFrame`, `solveCharacterTether`, `createVehicle`, `createVehicleEx`, `setVehicleInput`, `vehicleWheels`, `createHumanoidRagdoll16`, `ragdollBones`.
- **Queries & zero-copy snapshots:** `QueryFilter` (`includeSensors` honored across all queries), `rayCast`, `rayCast(origin:direction:maxDistance:filter:)`, `rayCastEx`, `rayCastAll`, `rayCastAllEx`, `queryShapeRay`, `queryShapesDistance`, `queryBodiesDistance`, `overlapSphere`, `overlapSphereDetailed`, `overlapCapsule`, `shapeCastCapsule`, `shapeCastCapsule(filter:)`, `closestPoint`, `closestPoint(filter:)`, `snapshotRenderInstanceCount`, `snapshotRenderInstances(cameraOrigin:activeOnly:into:)`, `terrainGridInfo`, `copyTerrainHeights(_:into:)`, `waterGridInfo`, `copyWaterSurface(_:into:)`, `copySoftVertices(_:into:)`, `copySoftTriangles(_:into:)`, `copySoftEdges(_:into:)`, `copyFemVertices(_:into:)`, `copyFemSurfaceTriangles(_:into:)`, `copyHairVertices(_:into:)`, `copyHairStrandOffsets(_:into:)`.

## Progressive-Disclosure Routing Table

| Developer Goal | Reference Doc (`skills/boil/`) | Compact Recipe (`skills/boil/`) | Full Exemplar (`swift/Sources/BoilExemplars/`) |
| :--- | :--- | :--- | :--- |
| Engine internals, L0–L7 DAG, P/E Hetero-FAC2, `ThermalGovernor`, SME2, 31 Metal kernels, ring-buffered `MetalRuntime` | `references/architecture-and-apple-silicon.md` | — | — |
| Metal 4+ rendering, bidirectional GPU handoff, `FixedTimestepClock`, `PoseInterpolator`, iOS 26 shipping | `references/metal4-swift-integration.md` | `examples/minimal_metal4_loop.swift`, `examples/swiftui_metal4_view.swift` | — |
| Rigid bodies, scaled/transformed shapes, collision groups, 12 joints, fatigue/6-DOF limits, filtered queries | `references/rigid-joints-and-queries.md` | — | `RigidCcdJointsExemplar.swift` |
| Interstellar `WorldPos` (`10¹⁵ m`), `ReferenceFrame` hierarchy/kinematics, N-body + J2, rails, EM, thermal | `references/space-frames-and-fields.md` | `examples/floating_origin_space.swift` | `SpaceEvaFieldsExemplar.swift` |
| Deformable terrain, edit logs, SDF tunnels, hydro surfaces, 2.5D/3D GPU water velocity, air wake, air-breathing engines, rotors & swept wings | `references/terrain-and-fluids.md` | `examples/terrain_water_gpu_sync.swift` | `PlanetaryRoverSoilExemplar.swift`, `OceanHydrodynamicsExemplar.swift`, `AeroRocketThermalExemplar.swift` |
| XPBD cloth/cables, soft sleep/ignore, FEM solids, GPU hair SoA, characters, vehicles, ragdolls | `references/soft-fem-hair-and-actors.md` | `examples/soft_fem_hair_render.swift` | `ContinuumSoftFemHairExemplar.swift`, `ActorsRagdollQueriesExemplar.swift` |
| Gotchas, multi-header ABI v2, BCK1 v5 checkpoints, async fence traps, `verify_local.sh` & CI gates | `references/traps-checkpoints-and-ci.md` | — | `UnifiedAppleSiliconExemplar.swift` |

## Stuck? Grep Headings & Verify

```bash
grep -rn "^## " skills/boil/references/

# One-command full local Apple Silicon verification
./tools/verify_local.sh

# Narrow inner-loop checks (CMake uses .build/cmake-release to avoid colliding with SwiftPM .build/release)
python3 tools/check_architecture.py --strict-no-legacy --fail-on-warnings
python3 tools/check_invariants.py --suite all
ctest --test-dir .build/cmake-release --output-on-failure
./tools/build_xcframework.sh
METAL_DEVICE_WRAPPER_TYPE=1 swift test
swift run BoilShowcaseApp --headless --exemplar <id> --steps 120
```

Valid `--exemplar` IDs: `rigid-ccd-joints`, `planetary-rover-soil`, `ocean-hydrodynamics`, `aero-rocket-thermal`, `continuum-soft-fem-hair`, `space-eva-fields`, `actors-ragdoll-queries`, `unified-apple-silicon`.

## Key Repo Paths

- Public API & multi-header C11 ABI v2: [include/boil/boil.hpp](../../include/boil/boil.hpp), [include/boil/boil_c.h](../../include/boil/boil_c.h), [include/boil/boil_c_ext.h](../../include/boil/boil_c_ext.h), [include/boil/boil_c_gpu.h](../../include/boil/boil_c_gpu.h)
- Swift 6 wrapper & Metal 4+ blueprint: [swift/Sources/Boil/](../../swift/Sources/Boil/), [swift/Sources/BoilMetal4/](../../swift/Sources/BoilMetal4/)
- Cross-platform viewport & exemplars: [swift/Sources/BoilShowcaseApp/Metal4ViewportView.swift](../../swift/Sources/BoilShowcaseApp/Metal4ViewportView.swift), [swift/Sources/BoilExemplars/BoilExemplarRegistry.swift](../../swift/Sources/BoilExemplars/BoilExemplarRegistry.swift)
- Architecture & invariants: [AGENTS.md](../../AGENTS.md), [tools/check_architecture.py](../../tools/check_architecture.py), [tools/check_invariants.py](../../tools/check_invariants.py)

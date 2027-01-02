# Boil Traps, BCK1 v5 Checkpoints, Telemetry & CI Gates

Quick-reference guide to verified Boil engine, C11 ABI, Swift 6, and pure Metal 4+ pitfalls, plus checkpoint semantics, profiling hooks, and CI gates.

---

## Verified Physics & API Traps

### `mass == 0` Auto-Computes Mass (Never Makes a Body Static)
For `motionType == .dynamic`, `BodyDesc.mass == 0` (the default) asks Boil to auto-compute mass and inertia from shape volume and material density. To create an immovable body, always pass `motionType: .static` (or `.kinematic` for scripted motion).

### Sleeping Bodies Freeze Domain Forces
Call `try world.setBodyCanSleep(body, canSleep: false)` on orbital, aerodynamic, electromagnetic, thermal, rocket, buoyed, motorized-gear, and FEM-impactor bodies. Otherwise the island sleeper puts slow or coasting bodies to sleep and skips domain force accumulation (e.g., `air_solver.cpp` `compute_body_wrenches` iterates `active_slots()` and skips sleeping bodies with `active_flags[slot] == 0u`).

### Inverted DOF Mask Bit Polarity
- `DofMask` (rigid body `BodyDesc.dofMask`, `setBodyDofMask`): **bit = 1 means FREE** (e.g., `.plane2D = [.tx, .ty, .rz]`, `.all = 0x3F`).
- `JointDofLockMask` (6-DOF `JointDesc.dofLockedMask`): **bit = 1 means LOCKED** (e.g., `.none = []` frees all 6 axes, `.all = 0x3F` locks all 6 axes).

Mixing these masks silently freezes or frees the wrong axes.

### `CharacterGroundState.inAir` ABI Mapping
The public C11 ABI and Swift enum define `CharacterGroundState.inAir == 3` (`onGround = 0`, `onSteepGround = 1`, `notSupported = 2`, `inAir = 3`), whereas the internal L5 `actors::GroundState::InAir` enum is `2`. Always use the named enum cases across the boundary; never hardcode raw `2` when inspecting public character states.

### Soft / FEM / Hair Coordinates & Floor Heights Are Local to Live `origin`
- `softVertices(_:)`, `femVertices(_:)`, and `hairVertices(_:)` return positions **local to the object's live recentered origin** (`softOrigin`, `femOrigin`, `hairOrigin`). Re-query the origin **every frame** before submitting to Metal 4 or computing world-space positions.
- `setSoftFloor(_:enabled:floorY:)` and `FemSolidDesc.floorY` are **local to `origin.y`**, not world `Y = 0`. A cloth spawned at `origin.y = 4.0` with `floorY = 0.0` collides with a floor at world `Y = 4.0`.

### Atmosphere Must Be Configured Before Wind or Air Physics
`setAmbientWind(_:)` and `configureAirPhysics(...)` return `BoilError.invalidState` unless `setAtmosphereEx(_:)` or `setPlanetaryAtmosphere(...)` has already been called on that `BoilWorld` (guarded by `core.has_atmosphere`).

### Water Grid Centering & 3D GPU Water Gating
- `createWater(origin:cellSize:dimX:dimY:dimZ:...)` **centers** the shallow-water grid in XZ around `origin` (`shallowOriginX`/`shallowOriginZ` span approximately `[-0.5 * dim * cellSize, +0.5 * dim * cellSize]`).
- Gate `enable3DGPU` on **both** `Metal4PowerCoordinator.allows3DGpuWater(for: profile)` (returns `false` in Low Power Mode, `.batterySaver`, and `.cpuOnly`) **and** a non-nil `BoilMetallibLocator.locate()` path (`BoilMetallibLocator` lives directly in `Boil` and checks `Bundle.main` first!) so `boil.metallib` is actually loaded.

### `setBodyMassPropsConserving` Shift Semantics
- When `comShiftLocal == .zero`: scales linear velocity by `m0 / m1` to conserve linear momentum `p = m * v`, and solves `omega1 = I1^-1 * L0` to conserve angular momentum `L`.
- When `comShiftLocal != .zero`: shifts the body's position by `r_shift = q * comShiftLocal`, applies the kinematic COM velocity transfer `v1 = v0 + omega0 x r_shift`, conserves `L`, and triggers bounds + broadphase re-optimization.

### `splitBodyConserving` Destroys the Parent Atomically
`splitBodyConserving(...)` removes the parent body and cleans up its attachments immediately inside the same call. Explicitly destroy or rebind any attached joints **before** splitting so callers do not hold stale joint handles.

### `JointKind.gear` Requires a Dynamic Driver
A `JointKind.gear` constraint transfers angular impulse between two dynamic bodies. Passing a kinematic `bodyA` imparts **zero** gear impulse; attach a dynamic driver body to a hinge motor (or apply torque) with `setBodyCanSleep(driver, canSleep: false)`.

### `sampleSphericalTerrainAltitude` Sign & Crater Radius Clamp
- `sampleSphericalTerrainAltitude(_:at:)` returns `r - surface_radius` (signed altitude **above** the deformed surface). At the floor of an excavated crater, `surface_radius` decreases, so the altitude measured at the original radius **increases positively**.
- When calling `applySphericalTerrainCrater`, keep `footprintRadius <= 0.25 * radiusMeters` to avoid angular clamp inversion inside the spherical heightfield crater kernel.

### `VehicleController` Forward Axis
Chassis local forward is **`+Z`** (`+Y` up, rear wheels at `-Z`, front steerable wheels at `+Z`). Orient chassis geometry and camera chase vectors accordingly.

### Broadphase Rebuild After Bulk Setup
Call `world.optimizeBroadphase()` once after bulk-inserting static bodies, terrains, or initial scene fixtures to tighten the BVH before stepping.

### `BoilWorld` Is Intentionally Non-`Sendable`
`BoilWorld` is a single-writer physics universe wrapping the C11 ABI pointer. Own it on `@MainActor` or a single dedicated simulation actor/thread, and exchange value-type snapshots (`WorldPose`, `Telemetry`, `BoilBodyRenderInstance` buffers) across concurrency boundaries.

---

## Verified Metal 4+ & SwiftPM Traps

### Link `libc++` in SwiftPM
`Boil.xcframework` ships `libboil.a` as a C++20 static library. Any SwiftPM target linking `BoilC` / `Boil` must include `.linkedLibrary("c++")` in `linkerSettings` (see `Package.swift`).

### `MTL4RenderPipelineDescriptor` Has No `depthAttachmentPixelFormat`
Do not set `depthAttachmentPixelFormat` on `MTL4RenderPipelineDescriptor` — the property does not exist in Metal 4. Depth format comes directly from `MTL4RenderPassDescriptor.depthAttachment.texture` when encoding the pass.

### Required Encoder Options & `blendingState` Enum
- `commandBuffer.makeRenderCommandEncoder(descriptor: rpd, options: [])` has **no** single-argument overload; always pass `options:`.
- Color attachment blending uses the `MTL4BlendState` enum: `.disabled`, `.enabled`, or `.unspecialized` (not `isBlendingEnabled = Bool`).

### `drawIndexedPrimitives` Uses `MTLGPUAddress` & `primitiveType:`
In `MTL4RenderCommandEncoder`, pass:
```swift
renderEnc.drawIndexedPrimitives(
	primitiveType: .triangle,
	indexCount: indexCount,
	indexType: .uint32,
	indexBuffer: indexBuffer.gpuAddress,
	indexBufferLength: indexBuffer.length
)
```
Note the `primitiveType:` label, `MTLGPUAddress` (`buffer.gpuAddress`), and explicit `indexBufferLength:` (`buffer.length`).

### Per-Command-Buffer Residency Sets & 32-Set Queue Limit
- `cb.beginCommandBuffer(allocator:)` clears per-command-buffer residency bindings — call `cb.useResidencySet(context.residencySet)` **every frame**.
- An `MTL4CommandQueue` supports at most **32** attached residency sets (`Metal4DeviceContext.maxTotalResidencySets = 32`). Reuse one shared residency set per context plus attached `CAMetalLayer.residencySet` instances, and call `context.detachLayerResidencySet(layer)` on view teardown.

### Exact `CAMetalLayer` Presentation Order
Attach `layer.residencySet` via `context.attachLayerResidencySet(layer)` and submit in this exact order:
1. `context.queue.waitForDrawable(drawable)`
2. `context.queue.commit([cb], options: commitOptions)`
3. `context.queue.signalDrawable(drawable)`
4. `drawable.present()`

Reordering `waitForDrawable` / `signalDrawable` causes tearing, deadlocks, or Metal 4 validation failures.

### Clear Renderer Handle Caches & Respect Async GPU Fence Rules
- **`renderer.clearCaches()`:** `Metal4SceneRenderer` caches GPU terrain and water mesh allocations keyed by generational `Handle`. Whenever you destroy or replace a `BoilWorld`, call `renderer.clearCaches()` (verified in [Metal4SceneRenderer.swift](../../../swift/Sources/BoilMetal4/Metal4SceneRenderer.swift)) so recycled handle indices cannot alias stale heightfield/water GPU buffers.
- **True non-blocking GPU-side read fence (`asyncGpuStep`):** When `world.setAsyncGpuStep(true)` is enabled, `step_pipeline.cpp` invokes `flush_deferred_batch_async()` **only on the final substep** (`core.async_gpu_step && is_final_substep`) so earlier substeps remain CPU-deterministic, and calls **`wait_pending_async_only()`** at step entry so `setGpuReadFence` (`Metal4GpuSyncBridge.recordRenderReadFence(on: world, event: context.frameEvent, value: context.frameIndex)`) executes on the GPU via **`[mtl4_queue waitForEvent:]`** with **zero CPU stall** when no CPU write mutates exported GPU buffers. Targeted CPU write sites (`AirWakeGrid::wait_gpu_before_write()`, `MetalRuntime::buffer_contents()`, `destroy_buffer()`) still guard mutations via `wait_if_buffer_externally_read`, and `world.stateHash` guards async reads automatically via `wait_if_pending_async_only()`. Both queues **must** share the exact same `MTLDevice` (`Metal4DeviceContext(world:)`).

### Portable Apple Silicon Baseline (`SIGILL` Prevention)
Both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `tools/build_xcframework.sh` default to **`apple-m1`**, producing slices portable across **M1–M5 Macs and A14–A20 iOS devices** while runtime-probing `FEAT_WFxT` and `FEAT_SME2` on M4/M5/A19/A20. Never ship an XCFramework built with `--cpu apple-m4` or `--cpu apple-m5` (risks `SIGILL` on older hardware); reserve `apple-m5` for single-machine local benchmarks.

### Packaging, `boil.metallib` & iOS Simulator Boundary
- **Check `world.gpuStatus().libraryLoaded` after init:** Missing or unreadable `metallibPath` falls back softly to CPU without throwing from `BoilWorld(desc:)`. Check `try world.gpuStatus().libraryLoaded` whenever Metal compute is expected. External headless SwiftPM `swift test` targets without an `.app` bundle should set `BOIL_METALLIB_PATH` (or pass `metallibPath:` directly) when enabling `enableMetalGPU: true`.
- **`BoilMetallibLocator` lives directly in `Boil`** and checks `Bundle.main` first among automatic discovery paths (ahead of repo walks), with **strict `ios-arm64-simulator` metallib matching** on iOS Simulator (never mix a device `ios-arm64` metallib into a simulator build). Consumer `.app` targets should embed the slice-matched `boil.metallib` (`macos-arm64` / `ios-arm64` / `ios-arm64-simulator`) via this Xcode Run Script build phase (handles explicit `BOIL_XCFRAMEWORK_DIR`, local/sibling SwiftPM checkouts, and deep DerivedData `SourcePackages/artifacts/...` paths, failing loudly if missing):
  ```sh
  if [ "${PLATFORM_NAME}" = "macosx" ]; then SLICE="macos-arm64"
  elif [ "${PLATFORM_NAME}" = "iphonesimulator" ]; then SLICE="ios-arm64-simulator"
  else SLICE="ios-arm64"; fi
  METALLIB=""
  for BASE in "${BOIL_XCFRAMEWORK_DIR:-}" "${SRCROOT}" "${SRCROOT}/.." "${BUILD_DIR%/Build/*}"; do
    [ -n "${BASE}" ] && [ -d "${BASE}" ] || continue
    METALLIB=$(find "${BASE}" -maxdepth 10 -path "*/Boil.xcframework/${SLICE}/boil.metallib" -print -quit 2>/dev/null || true)
    [ -n "${METALLIB}" ] && break
  done
  if [ -z "${METALLIB}" ]; then echo "error: boil.metallib not found for slice ${SLICE}; run ./tools/build_xcframework.sh --ios or set BOIL_XCFRAMEWORK_DIR" >&2; exit 1; fi
  cp "${METALLIB}" "${TARGET_BUILD_DIR}/${UNLOCALIZED_RESOURCES_FOLDER_PATH}/boil.metallib"
  ```
- **iOS Simulator:** Compiles with **`BOIL_HAS_METAL4_SDK == 0`** (`sync_event == nil`, Metal 3.2 compute fallback inside `libboil.a`), while `BoilMetal4` strictly requires physical Metal 4 hardware (`device.supportsFamily(.metal4)`).
- **`MTLB` OS deployment-target floor:** Shipped `boil.metallib` slices must stamp deployment targets `<= macOS 15.0` (`macos-arm64`) and `<= iOS 18.0` (`ios-arm64` / `ios-arm64-simulator`) via `-mmacosx-version-min` / `-mios-version-min` / `-miphonesimulator-version-min` (enforced by `CMakeLists.txt`, `tools/build_xcframework.sh`, and `check_invariants.py`). Never ship host-OS-stamped metallibs, which fail to load on older deployment targets.

### High-Speed `PoseInterpolator`, Catch-Up Capture & Swap-Remove Safety
- **`teleportSnapDistance` defaults to `.greatestFiniteMagnitude`** (distance auto-snap disabled) so aerospace/orbital/reentry craft traveling up to `7,500 m/s` (`62.5 m/tick` at 120 Hz) never snap mid-flight. Opt into `PoseInterpolator(teleportSnapDistance: 8.0)` explicitly for ground games.
- **Catch-up spike capture:** Inside `FixedTimestepClock` loops, call `poseInterpolator.captureAfterStep(...)` only on the final 2 substeps (`if i >= tick.stepsToRun - 2`) to avoid wasted snapshots.
- Always call `captureInitial(world:cameraOrigin:)` on init, world reset, camera teleport, Kepler warp, or checkpoint restore (and `snap()` right after paused manual steps/actions); otherwise bodies interpolate across a discontinuity.
- `PoseInterpolator` tracks bodies by generational handle key `(UInt64(generation) << 32) | UInt64(index)` so `BodyStore` swap-remove never smears unrelated bodies, and applies `prevCameraOrigin.relativeOffset(from: cameraOrigin)` / `currCameraOrigin.relativeOffset(from: cameraOrigin)` so crossing a 4,096 m cell boundary never produces a single-frame snap.

### CMake `.build/cmake-release` vs SwiftPM `.build/release` Collision
Never configure CMake with `-B .build/release`: SwiftPM owns `.build/release` for its Release build scratch and binary layout, so sharing the directory corrupts or clobbers artifacts. Always use `-B .build/cmake-release` for CMake builds, CTest, and benchmark binaries.

---

## BCK1 v5 Deterministic Checkpoints & State Hashing

- **Rollback/Rewind Scope (NOT a general save-game format):** `BCK1` v5 is an **exact-topology deterministic rollback/rewind snapshot** for restoring an identical live world graph (body/constraint/soft/FEM/hair/vehicle/character counts must match). Rollback coverage includes **soft-body torn edge state, edge rest lengths/compliances/tension-only flags, dynamic pins & ignored bodies (`SFT1`)**, **compound child-enabled masks, frame attachments, per-body `AirBodyParams` & `BuoyancyBodyParams` (`AUX1`)**, **gravity source active/center**, **ambient wind & aero/hydro control deflections**, **full mutable `AeroSurface` descriptors (`AER2`), lossless 3D `AirWakeGrid` state (`WAK1`), `CollisionGroupFilter` subgroup pair/ignore tables (`FLT1`), character frames/config/ignored bodies (`CHR1`), rebound joint topology & fatigue/yield/collide flags (`JNT1`)**, and **rigid body runtime overrides** (in addition to body/frame/joint/terrain/water/FEM/hair/actor state). It is **not** a general save-game format across dynamic spawns/splits/destroys, and it still **omits** `EmSolver`, `TerrainEditLog` (use `exportTerrainEditLog` / `replayTerrainEditLog`), and `EjectaRingPool`.
- **Two-pass Swift API**: `world.exportCheckpoint() -> Data` queries required byte length with `dst = nil`, allocates exact `Data`, and writes the `BCK1` v5 stream. `world.importCheckpoint(_:)` rejects empty/oversized inputs before touching C++.
- **Checksums vs. `stateHash`**:
  - `BCK1` v5 payload integrity uses **XXH3-64** (`core::xxh3_64`; stored in the 64-bit header field historically named `fnv1a_checksum` for v4 layout compatibility, while v4 import still verifies `fnv1a_64`).
  - `world.stateHash` (`BodyStore::compute_deterministic_state_hash()`) computes **FNV-1a-64** (offset basis `0xCBF29CE484222325`) over live sparse body slot indices, generations, poses, velocities, and active flags.
- **Lossless v5 Trailer Sections**:
  - `SDF2` (`0x32464453`, sparse `SdfVolume` bricks): exact bit-preserving tags separating uniform (`0x00..0x02`) from mixed raw/masked FP32 (`0x10..0x11`).
  - `WAT2` (`0x32544157`, Metal 4 FP16 3D `WaterSolver`): strict zero-skip mask keeps only raw `0x0000u` skipped so **signed negative zero `-0.0h` (`0x8000u`) is preserved verbatim**, alongside the Jacobi ping-pong flag `p_in_b` and active 3D dims.
  - `AER2`: full mutable `AeroSurface` descriptors plus `aero_meta` (preserving live area/sweep/chord mutations and deactivation state).
  - `WAK1`: lossless 3D `AirWakeGrid` velocity/state snapshot.
  - `FLT1`: `CollisionGroupFilter` subgroup enable flags, pair collision matrices, and ignored-subgroup masks.
  - `CHR1`: character reference frames (authored `localPos`/`localRot`/`localVel`, `attached`, `seated`, `zeroG`), controller config, and ignored body lists.
  - `JNT1`: rebound joint topology (`bodyA/B`, local anchors/axes/normals, `refRelRot`), fatigue/yield thresholds, and collide-connected flags.
  - `SFT1`: soft-body edge rest lengths, compliances, tension-only flags, dynamic pins, and ignored body lists.
  - `SFC1`: recenter-safe mutable `SoftBodyConfig` (floor/water elevations, wind, drag, damping, substeps/iterations, gas/buoyancy), captured adiabatic rest volume, local sphere colliders, and per-bend compliances.
  - `AUX1`: compound child-enabled masks, frame attachments, per-body `AirBodyParams`, and per-body `BuoyancyBodyParams`.
  - `AUX2`: `VehicleInput`, `SixDof` per-DOF motor telemetry & peak/base accumulators, body thermal-ablation config, soft edge `break_strain`, and runtime atmosphere/water/material config.
- **Transactional 2-Pass Restore**: `importCheckpoint` runs Pass 1 (`process_payload<false>`) validating magic, version (`4` or `5`), XXH3-64 checksum, exact object counts, finite values (rejecting NaN/Inf/truncation/corruption), and reserving all allocations before Pass 2 (`process_payload<true>`) atomically commits state and rebuilds broadphase bounds.
- **Cross-Core Determinism**: `CMakeLists.txt` defaults `BOIL_DETERMINISTIC_FP=ON` and compiles with `-ffp-contract=off`. Thread-count-independent island thresholds yield bit-exact `stateHash` parity across `1T`, `6T`, `8T`, and `18T` worker configurations.

---

## Telemetry & 120 Hz Budget Profiling

- **Per-Step Phase Breakdown**: `try world.telemetry()` returns `Telemetry` with microsecond timings for `stepTimeUs`, `broadphaseUs`, `narrowphaseUs`, `solverUs`, `softUs`, `fluidUs`, and `terrainUs`, plus `activeBodies`, `activeIslands`, `contacts`, `gpuDispatches`, `thermalState` (`.nominal` / `.fair` / `.serious` / `.critical`), and `lowPowerMode`.
- **120 Hz Frame Budget**: 8.33 ms total per frame. Keep `world.setGpuRenderActive(true)` (or call `Metal4PowerCoordinator.apply(to:gpuRenderActive:preferredProfile:)`) while rendering so `ThermalGovernor` balances compute contention without silently nerfing default solver quality (`12` velocity / `3` position iterations).
- **Battery / Thermal Guard**: `allow_all_core_fanout` defaults to `false` and activates only under `PowerMode::Performance`, `!low_power_mode`, and thermal levels `Nominal` or `Fair`.
- **Metal 4 API Validation**: Run interactive apps or `swift test` with `METAL_DEVICE_WRAPPER_TYPE=1` to catch residency-set omissions, barrier hazards, and drawable ordering bugs immediately:
  ```sh
  METAL_DEVICE_WRAPPER_TYPE=1 swift test
  ```
- **Apple `xctrace` CPU & GPU Flame-Chart Profiling (macOS & Physical iOS)**: Capture real CPU stacks (`Time Profiler`) and hardware GPU compute/vertex/fragment/blit intervals (`Metal System Trace`) on Release builds, then export XML tables (`time-profile`, `metal-gpu-intervals`, `metal-residency-set-resource-event`, `metal-command-buffer-error`, `graphics-compiler-spill-events`):
  ```sh
  xcrun xctrace record --template "Time Profiler" --output cpu.trace --launch -- ./MyBoilApp
  xcrun xctrace record --template "Metal System Trace" --output gpu.trace --launch -- ./MyBoilApp
  # Physical iOS device (list UDIDs via `xcrun xctrace list devices`):
  xcrun xctrace record --device <UDID> --template "Metal System Trace" --output ios_gpu.trace --launch -- <bundle-id>
  xcrun xctrace export --input gpu.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]'
  ```
  Watch for: (1) unexpected GPU gaps between `BoilBatchCompute` and your render compute/vertex pass (indicates an accidental CPU `wait_if_pending_async()` between `step()` and `commit`), (2) bursty `metal-residency-set-resource-event` counts (batch allocations via `commitResidencyIfNeeded()` before commit), and (3) non-zero rows in `metal-command-buffer-error` or `graphics-compiler-spill-events`.

---

## Boil CI & Contribution Gates

Run the one-command local verification runner on Apple Silicon (`./tools/verify_local.sh`, covering architecture, invariants, CMake/CTest, strict C11 header compile, XCFramework, `METAL_DEVICE_WRAPPER_TYPE=1 swift test`, Release headless showcase, live skill recipes, and an external SwiftPM consumer smoke test), or run the zero-build Python gates directly before pushing:

```sh
./tools/verify_local.sh

python3 tools/check_architecture.py --strict-no-legacy --fail-on-warnings
python3 tools/check_invariants.py --suite all
```

### `tools/check_architecture.py`
- **LOC caps**: `WARN` above **800 LOC** (fails under `--fail-on-warnings`), hard cap **1,000 LOC** across `include/boil`, `src`, and `shaders`.
- **Strict DAG**: Acyclic layer ordering `L0_core < L1_substrate < L2_geometry < L3_matter < L4_spatial < L5_domains < L5_actors < L6_world < L7_api`. Zero upward edges, zero cycles, zero `L5_domains <-> L5_actors` cross-edges, and zero sibling cross-domain edges inside `L5_domains/*` or `L5_actors/*`.
- **Hermetic public headers**: `include/boil/` cannot leak `arm_neon.h`, `arm_sme.h`, `Metal/`, `Foundation/`, `#import`, Objective-C syntax, or internal `L0_..L7_` headers.
- **Apple Silicon exclusive**: Zero legacy `Jolt/`, x86/SSE/AVX/VSX/RVV, Windows/Linux/Android/WASM, or DX12/VK/WGPU tokens.

### `tools/check_invariants.py` (`--suite manifests|abi|discipline|proofs|swift_skills|all`)
- **`manifests`**: Explicit CMake registration of all `src/*.{cpp,mm}`, `shaders/*.metal`, and `tests/test_*.cpp`; required flags (`if(NOT APPLE)`, `-Wall -Wextra -Wpedantic -Werror`, `-fno-exceptions`, `-fno-rtti`, `-ffp-contract=off`, `-fobjc-arc`, `BOIL_DETERMINISTIC_FP=ON`, `boil_arch_lint`); portable `apple-m1` default in both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `tools/build_xcframework.sh` (`TARGET_CPU`); SwiftPM 6.2 `Package.swift` entries (`.macOS(.v15)`, `.iOS(.v18)`, `.linkedLibrary("c++")`, all 6 targets); zero legacy dirs (`Jolt`, `Build`); zero tracked build outputs (`.a`, `.o`, `.metallib`, `.build/`, `dist/`).
- **`abi`**: Pure C11 across multi-header `include/boil/{boil_c.h,boil_c_ext.h,boil_c_gpu.h}` outside `#ifdef __cplusplus`; `BOIL_C_API` export visibility macro on every C11 declaration; `BOIL_C_ABI_VERSION >= 2`; **>= 283** unique C11 functions (`194` core + `81` parity + `8` GPU interop) with 100% 1:1 parity against column-0 definitions in `src/L7_api/boil_c_api{,_ext,_v2,_v3,_v4,_v5}.cpp`; `FROZEN_CORE_ABI_SYMBOLS` compatibility lock (including `boil_atmosphere_set_gas_and_gusts`, `boil_water_create_ex`, `boil_orbital_compute_elements`, `boil_query_shape_cast_capsule_filtered`, `boil_world_get_metal_device`, `boil_world_get_domain_gpu_buffer`, `boil_gpu_release_native_object`); `module BoilC` in `include/boil/module.modulemap` exporting all 3 headers; Blood FFI & 100% (283/283) Swift binding parity across `swift/Sources/Boil/*.swift`; 80-byte `BoilBodyRenderInstance` C11 ↔ Metal 4 stride lock.
- **`discipline`**: No nondeterministic primitives (`unordered_map`, `unordered_set`, `rand`, `random_device`, `time`) in `L2..L6`; zero exceptions/RTTI (`throw`, `catch`, `dynamic_cast`, `typeid`) in `src/`; `BodyStore` dense SoA parity with **max 47 dense columns**; `ThermalGovernor` defaults (`12`/`3` iters, `allow_all_core_fanout = false`); `kSpaceCellSize = 4096.0` lock; all 31 Metal kernels referenced; pure Metal 4+ ONLY guard across `swift/` and `skills/boil/examples/`; SPDX headers on every C++, Metal, and Swift file.
- **`proofs`**: Presence & CMake registration of all 11 mandatory proof suites, 3 benchmark harnesses (`boil_bench`, `boil_cruel_stress`, `boil_driftfall_2x`), and the 19-scene Blood showcase (`examples/blood_showcase/run.sh` executable).
- **`swift_skills`**: Presence & registry wiring of all 8 Swift 6 + Metal 4+ exemplars, `@available(macOS 26.0, iOS 26.0, *)` gating on `Metal4DeviceContext.swift` & `Metal4SceneRenderer.swift`, `BoilShowcaseApp` (`--headless`), `BoilTests` (`@Test`), progressive-disclosure `skills/boil/` (`SKILL.md <= 250 LOC`, 7 references, 5 recipes), zero broken relative markdown links, and clean root `AGENTS.md`.

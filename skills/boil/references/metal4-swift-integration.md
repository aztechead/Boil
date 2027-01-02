# Metal 4+ & Swift 6 Integration Reference

Pure Metal 4+ playbook for integrating `Boil` and `BoilMetal4`. `Package.swift` sets the platform floor to **`.macOS(.v15)` / `.iOS(.v18)`** so core `Boil` + `BoilC` link natively from macOS 15+ / iOS 18+ packages (such as Driftfall `next`) with zero `@available` guards, while `BoilMetal4`, `BoilExemplars`, and `BoilShowcaseApp` gate all pure Metal 4+ types with **`@available(macOS 26.0, iOS 26.0, *)`**. Zero legacy Metal 3 command encoder or `MTKView` paths.

## Metal 4+ Object Lifecycle & Ownership

Implemented in [swift/Sources/BoilMetal4/Metal4DeviceContext.swift](../../../swift/Sources/BoilMetal4/Metal4DeviceContext.swift):

1. **Capability gate & same-device pairing:** Prefer `try Metal4DeviceContext(world: world, label: "MyApp")` (implemented in [Metal4GpuInterop.swift](../../../swift/Sources/BoilMetal4/Metal4GpuInterop.swift)) so the renderer shares `world`'s exact `MTLDevice` whenever Metal is active (`context.matchesWorldDevice(world)` checks both `ObjectIdentifier` and `registryID`). Both initializers require `device.supportsFamily(.metal4)` (throw `Metal4Error.metal4Unsupported` otherwise).
2. **Core long-lived objects:**
   - `queue: any MTL4CommandQueue` via `device.makeMTL4CommandQueue(descriptor:)`
   - `compiler: any MTL4Compiler` via `device.makeCompiler(descriptor:)`
   - `allocators: [any MTL4CommandAllocator]` — ring of `maxFramesInFlight = 3` allocators via `device.makeCommandAllocator(descriptor:)`
   - `commandBuffer: any MTL4CommandBuffer` via `device.makeCommandBuffer()`
   - `residencySet: any MTLResidencySet` via `device.makeResidencySet(descriptor:)` (`initialCapacity = 64`), registered once with `queue.addResidencySet(residencySet)` and committed
   - `frameEvent: any MTLSharedEvent` via `device.makeSharedEvent()` for per-slot allocator fence values
   - `makeArgumentTable(...)` factory on `Metal4DeviceContext` creates per-frame-slot `MTL4ArgumentTable`s owned by `Metal4SceneRenderer` (`computeArgTables` and `renderArgTables`)
3. **Allocation residency batching & deferred retirement:** `makeSharedBuffer(length:label:)` (aligned to `max(length, 256)`, `[.storageModeShared]`), `makeTexture(descriptor:label:)`, `releaseBuffer(_:)`, `releaseTexture(_:)`, `reclaimRetiredResources()`, and `Metal4ExternalBufferCache.register` **batch changes by setting `residencyDirty = true`** (zero per-allocation commit spam). `Metal4SceneRenderer` flushes them automatically; custom renderers **must call `context.commitResidencyIfNeeded()` right before `queue.commit(...)`**. Use `releaseBuffer(_:)` / `releaseTexture(_:)` only when idle; during live rendering, call **`retireBuffer(_:afterEventValue:)` / `retireTexture(_:afterEventValue:)`** and let **`reclaimRetiredResources()`** remove residency only once `frameEvent.signaledValue >= afterEventValue`.
4. **Triple-buffer fence rhythm & checked timeouts:** `try waitForSlot(slot, timeoutMS: 5_000)` throws `Metal4Error.gpuExecutionFailed` on timeout before `allocators[slot].reset()`. `recordSlotSignal(slot: slot)` increments `frameIndex`, records `slotSignalValues[slot]`, and calls `queue.signalEvent(frameEvent, value:)`. Both `renderToLayer` (via `lastFeedbackBox.takeError()`) and `renderOffscreen` (via `result.errorMessage`) surface GPU commit feedback errors as `Metal4Error.gpuExecutionFailed` (and mirror the latest error in `Metal4RenderStats.lastGpuError`). `deinit` runs `waitIdle()` best-effort, drains retired resources, and removes all attached layer residency sets plus `residencySet`.
5. **Swift 6 ownership:** Both `BoilWorld` and `Metal4DeviceContext` are **intentionally non-`Sendable`**. Confine them to `@MainActor` (as `ShowcaseViewModel` does) or a single dedicated simulation/render owner. Pass immutable `Sendable` value snapshots (`Metal4FrameDescriptor`, `FloatingOriginCamera`, `Telemetry`, `Metal4RenderStats`) across actor boundaries.

## Metal 4 vs. Metal 3 Swift 6 API Rules

| Concern | Metal 4+ Rule (Use This) | Legacy Metal 3 (Do Not Emit) |
| :--- | :--- | :--- |
| Command queue | `device.makeMTL4CommandQueue(descriptor:)` → `any MTL4CommandQueue` | `device.makeCommandQueue()` |
| Command buffer lifecycle | `allocator.reset()` → `cb.beginCommandBuffer(allocator:)` → `cb.useResidencySet(residencySet)` → `cb.endCommandBuffer()` | `queue.makeCommandBuffer()` per frame |
| Shader & PSO compilation | `MTL4LibraryDescriptor` (`options.languageVersion = .version4_0`), `MTL4LibraryFunctionDescriptor`, `MTL4Compiler.makeLibrary` / `makeComputePipelineState` / `makeRenderPipelineState` | `device.makeLibrary(source:options:)`, `device.makeRenderPipelineState(descriptor:)` |
| Render pipeline descriptor | Omit depth format (`MTL4RenderPipelineDescriptor` has no `depthAttachmentPixelFormat`); configure `colorAttachments[0].blendingState = .enabled` / `.disabled` | `pipeDesc.depthAttachmentPixelFormat = .depth32Float`, `isBlendingEnabled = true` |
| Render encoder creation | `cb.makeRenderCommandEncoder(descriptor: rpd, options: [])` with `MTL4RenderPassDescriptor` | `cb.makeRenderCommandEncoder(descriptor:)` with `MTLRenderPassDescriptor` |
| Buffer/texture binding | `argTable.setAddress(buf.gpuAddress, index: i)` + `enc.setArgumentTable(argTable, stages: [.vertex, .fragment])` (or compute `enc.setArgumentTable(argTable)`) | `setVertexBuffer(_:offset:index:)`, `setFragmentBuffer(_:offset:index:)`, `setBuffer(_:offset:index:)` |
| Indexed draw calls | `drawIndexedPrimitives(..., indexBuffer: iBuf.gpuAddress, indexBufferLength: iBuf.length, instanceCount: ..., baseVertex: 0, baseInstance: ...)` | Passing `any MTLBuffer` directly to `drawIndexedPrimitives` |
| Compute + blit copies | `MTL4ComputeCommandEncoder` unifies compute dispatches and blit copies (`copy(sourceTexture:..., destinationBuffer:...)`) | Separate `MTLBlitCommandEncoder` |
| Per-CB residency | Re-call `cb.useResidencySet(context.residencySet)` after **every** `beginCommandBuffer(allocator:)` (resets per CB) | Assuming residency persists across command buffers |
| Cross-encoder barriers | Compute→render: `computeEnc.barrier(afterStages: .dispatch, beforeQueueStages: .vertex)` then `renderEnc.barrier(afterQueueStages: .dispatch, beforeStages: .vertex)`. Render→blit readback: `blitEnc.barrier(afterQueueStages: .fragment, beforeStages: .blit)` | Relying on implicit Metal 3 hazard tracking |
| Completion feedback | `MTL4CommitOptions().addFeedbackHandler { feedback in ... }` bridging into an `NSLock`-guarded `@unchecked Sendable` box (`Metal4CommitFeedbackBox`) | `cb.addCompletedHandler` on `MTLCommandBuffer` |
| Error handling | Typed throws: `throws(Metal4Error)` / `throws(BoilError)` | Untyped throwing where target API is typed |

## CAMetalLayer Presentation & SwiftUI Integration

Reference implementation: `Metal4SceneRenderer.renderToLayer(_:world:frame:)` in [swift/Sources/BoilMetal4/Metal4SceneRenderer.swift](../../../swift/Sources/BoilMetal4/Metal4SceneRenderer.swift) and [swift/Sources/BoilShowcaseApp/Metal4ViewportView.swift](../../../swift/Sources/BoilShowcaseApp/Metal4ViewportView.swift).

- **Layer configuration:** `pixelFormat = .bgra8Unorm`, `framebufferOnly = true`, `maximumDrawableCount = 3`, `isOpaque = true`, `device = viewModel.metalContext.device`.
- **Residency limit:** Always call `try context.attachLayerResidencySet(layer)` (attaches `layer.residencySet` to `queue`). Metal enforces a cap of **`maxTotalResidencySets = 32`** residency sets per queue; call `detachLayerResidencySet(layer)` on `dismantleNSView` / `dismantleUIView` / `viewDidMoveToWindow` (`window == nil`).
- **Exact Metal 4 presentation order:**
  ```swift
  context.queue.waitForDrawable(drawable)
  context.queue.commit([cb], options: commitOptions)
  context.queue.signalDrawable(drawable)
  context.recordSlotSignal(slot: slot)
  drawable.present()
  ```
- **SwiftUI + `CADisplayLink`:** Wrap `Metal4MacHostView` (`NSViewRepresentable`, overriding `makeBackingLayer() -> CALayer { CAMetalLayer() }`) on macOS or `Metal4TouchHostView` (`UIViewRepresentable`, overriding `class var layerClass: AnyClass { CAMetalLayer.self }`) on iOS. Forward `CADisplayLink` ticks through a weak-capturing `@MainActor` `DisplayLinkProxy` to avoid retain cycles; set `preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)` and add to `.main` in `.common` mode. Sync `drawableSize = bounds * backingScaleFactor` (or `screen.scale`) on layout and backing changes.

## Zero-Copy UMA Boil-to-Metal 4 Pipeline

`BoilWorld` exposes camera-relative unified-memory writers in [swift/Sources/Boil/BoilQueriesAndMetalInterop.swift](../../../swift/Sources/Boil/BoilQueriesAndMetalInterop.swift) so `Metal4SceneRenderer` never allocates per-frame CPU mirror arrays.

### Exact 80-Byte `BoilBodyRenderInstance` ↔ `BoilRenderInstanceGPU` Layout

Verified by `static_assert` in [src/L7_api/boil_c_api_v3.cpp](../../../src/L7_api/boil_c_api_v3.cpp#L455-L468) and `precondition` in `Metal4SceneRenderer.init`:

| Offset | Size | C11 `BoilBodyRenderInstance` | MSL `BoilRenderInstanceGPU` | Notes |
| :---: | :---: | :--- | :--- | :--- |
| `0` | 12 | `BoilVec3f position_rel` | `float4 pos_param0.xyz` | Relative to `cameraOrigin` |
| `12` | 4 | `float param0` | `float4 pos_param0.w` | Sphere `r`, Capsule/Cyl `r`, Tapered `topR`, Plane `constant`, Box `convexRadius` |
| `16` | 16 | `BoilQuatf rotation` | `float4 rotation` | `xyzw` unit quaternion |
| `32` | 12 | `BoilVec3f half_extents` | `float4 extents_param1.xyz` | Box `he`, Plane `normal`, SphericalTerrain radius |
| `44` | 4 | `float param1` | `float4 extents_param1.w` | Capsule/Cyl `halfHeight`, Tapered `bottomR` |
| `48` | 8 | `BoilHandle body` | `uint2 body_handle` | `(index, generation)` |
| `56` | 4 | `uint32_t shape_kind` | `uint shape_kind` | Matches `ShapeKind` (`0..17`) |
| `60` | 4 | `uint32_t material_id` | `uint material_id` | Palette fallback hash |
| `64` | 8 | `uint64_t user_data` | `ulong user_data` | Low 24 bits = sRGB tint (`boilUserColor`) |
| `72` | 1 | `uint8_t motion_type` | `uchar motion_type` | `0=static`, `1=kinematic`, `2=dynamic` |
| `73` | 1 | `uint8_t active` | `uchar active` | `0` dims sleeping bodies |
| `74` | 2 | `uint16_t flags` | `ushort flags` | Bit `0` = highlighted/sensor tint |
| `76` | 4 | `uint32_t reserved` | `uint reserved` | Padding to 80 bytes |

### Per-Frame Zero-Copy Sync Steps (`syncAndEncode`)

1. **Rigid instances (direct zero-alloc + ellipsoid shading):** Query `needed` from `poseInterpolator.instanceCount` (when active) or `world.snapshotRenderInstanceCount(activeOnly:)`. Grow triple-buffered `rawInstanceBuffers` / `sortedInstanceBuffers` geometrically (retiring old rings via `retireBuffer(_:afterEventValue:)`). Bind `rawInstanceBuffers[slot].contents()` as `UnsafeMutableBufferPointer<BoilBodyRenderInstance>` and fill it directly via `poseInterpolator.writeInterpolated(into:cameraOrigin:alpha:)` or `world.snapshotRenderInstances(cameraOrigin:activeOnly:into:)`. Bucket into `sortedInstanceBuffers[slot]` by `ShapeBucket` (`sphere`, `box`, `capsule`, `cylinder`, `plane`, `fallbackBox`; skipping `empty`, and skipping `heightField` / `sdfVolume` when explicit `terrains` overlays render them). In `rigid_vertex`, `shape_kind == 1u` handles both uniform spheres and non-uniformly scaled **ellipsoids** (`Scaled(Sphere)`): it scales the unit sphere by `extScale = (max(ext) > 0) ? max(ext, 1e-3) : float3(rFallback)` and transforms normals by `normalize(v.normal / extScale)`.
2. **Triple-buffered terrain heightfields (revision-gated):** Each `GridMeshCacheEntry` triple-buffers `scalarBuffers`, `vertexBuffers`, `paramsBuffers`, `externalVelBuffers`, `lastRevisions`, `lastOriginRels`, `lastTints`, and `needsDispatch` per frame slot (`maxFramesInFlight = 3`). Query `world.terrainGridInfo(handle)`; only when `info.revision != entry.lastRevisions[slot]` (or dimensions change) does `world.copyTerrainHeights(handle, into: scalarBuf)` write straight into `MTLBuffer.contents()`. Re-dispatch compute for that slot only when size, revision, `originRel`, or `tintColor` changed.
3. **Triple-buffered shallow-water `eta` + optional direct 3D velocity:** Query `world.waterGridInfo(handle)` and write directly into `entry.scalarBuffers[slot]` via `world.copyWaterSurface(handle, into:)`. When `Metal4WaterOverlay.useDirect3DGpuVelocity == true` and `context.matchesWorldDevice(world)`, acquire `GpuDomainKind.water3DVelocity` via `Metal4DomainGpuBuffer.acquire`, register it with `externalBufferCache`, and set `water3DDims = (activeDimX, activeDimY, activeDimZ, 1)`. Always mark `entry.needsDispatch[slot] = true` while waves animate.
4. **GPU compute mesh generation + barrier:** Encode `boil_m4_build_heightfield_mesh` (`8×8` threadgroups over `(dimX, dimZ)`) reading `scalarBuffer` (`buffer(0)`), writing 48-byte `Metal4ColoredVertex` (`buffer(1)`), reading 80-byte `Metal4HeightfieldParams` (`buffer(2)`), and sampling optional `device const half4 *water3DVel` (`buffer(3)`, or `dummyZeroBuffer` when unbound). Emit `computeEnc.barrier(afterStages: .dispatch, beforeQueueStages: .vertex)`, end compute, then emit `renderEnc.barrier(afterQueueStages: .dispatch, beforeStages: .vertex)` at the top of the render pass.
5. **Dynamic cloth, FEM, hair & lines:** Pack `Metal4DynamicMeshSubmission` into triple-buffered 48-byte `Metal4ColoredVertex` (`SIMD4` `position`, `normal`, `color`) buffers and `Metal4PolylineSubmission` / `Metal4DebugLine` into 32-byte `Metal4LineVertex` (`SIMD4` `position`, `color`) buffers (retiring replaced buffers via `retireBuffer`). Use `world.copySoftVertices(_:into:)` / `copyFemVertices(_:into:)` / `copyHairVertices(_:into:)` for zero-array-allocation reads, translated by `origin.relativeOffset(from: frame.camera.origin)`.
6. **Draw order inside the single render pass:** (1) opaque terrain meshes → (2) instanced rigid bodies by bucket → (3) dynamic cloth/FEM opaque meshes → (4) translucent shallow-water grids (`meshWaterPSO`, `depthWrite = false`) → (5) line-list hair/cables/rays (`linePSO`). Frame uniforms occupy 256-byte aligned slots inside `uniformBuffers[slot]` (`0` = opaque/rigid/lines, `1` = water shading mode).

## Bidirectional GPU-to-GPU Handoff Protocol (Opt-In)

Keep `world.step()` **synchronous by default** for `< 10k` rigids and CPU-staged scenes. Opt into overlapped async stepping **only** when your shaders consume GPU-resident buffers directly:

```text
Physics queue writes domain buffer ──► signals boilSyncEvent (physicsReady = sig)
                                              │
Render queue: waitForEvent(boilSyncEvent, value: physicsReady)
           ──► reads direct MTLBuffer via gpuAddress (no CPU stall)
           ──► signals context.frameEvent (renderFinished = frameIndex)
                                              │
Physics queue: setGpuReadFence(sharedEventRaw:raw, value:renderFinished)
           ──► wait_pending_async_only() at step entry -> GPU [mtl4_queue waitForEvent:]
               (zero CPU stall unless CPU writes mutate an exported buffer)
```

Implemented in [Metal4GpuInterop.swift](../../../swift/Sources/BoilMetal4/Metal4GpuInterop.swift) and `Metal4SceneRenderer.{renderToLayer,renderOffscreen}`:

- **Same-device requirement:** Always construct `try Metal4DeviceContext(world: world)` and check `context.matchesWorldDevice(world)`.
- **Exported zero-copy domains (`GpuDomainKind`):**

| `GpuDomainKind` | `GpuElementFormat` | `channel` | Layout / Scope |
| :--- | :--- | :---: | :--- |
| `.water3DVelocity` (`0`) | `.float16x4` (`half4`) | `0` | Canonical 3D grid `(z * activeDimY + y) * activeDimX + x` |
| `.water3DPressure` (`1`) | `.float16` (`half`) | `0` | Canonical 3D pressure field (`m_last_p_in_b` ping-pong resolved automatically) |
| `.air3DWakeVelocity` (`2`) | `.float16x4` (`half4`) | `0` | Active 3D atmospheric wake velocity buffer |
| `.hairPositionSoA` (`3`) | `.float32` (`float`) | `0/1/2` | Separate SoA channels: `0 = pos_x`, `1 = pos_y`, `2 = pos_z` |

- **Why soft cloth is excluded:** `step_domains_and_actors` ([src/L6_world/domain_stage.cpp](../../../src/L6_world/domain_stage.cpp)) runs CPU soft-soft pair collisions, `resolve_soft_body_rigid_collisions(...)`, and `enforce_floor_cpu()` every substep, and `SoftBodySim` remains on CPU whenever pins, volumes, pressure, adiabatic gas, water, or breakable edges are active. Because soft cloth requires CPU readback sync every step, exporting a raw persistent GPU buffer would mislead callers.
- **Ownership & residency caching (ping-pong safe):** `try Metal4DomainGpuBuffer.acquire(from: world, kind:handle:channel:)` transfers the `+1` CF-retained native `MTLBuffer` from `RawDomainGpuBufferLease` straight into Swift ARC (`takeRetainedValue()`). Register it in `Metal4ExternalBufferCache` keyed by `(kind, generation, index)` — it keeps up to **2 ping-pong `allocationID`s resident per key** (zero residency churn on alternating GPU ping-pong domains like `AirWakeGrid`), marks `context.markResidencyDirty()` (never committing per registration — call `context.commitResidencyIfNeeded()` before `queue.commit(...)`), and defers removing evicted/replaced buffers until `context.frameEvent.signaledValue >= afterEventValue`.
- **Bridge helpers, non-blocking GPU-side read fence & splash read/write caveat:** `Metal4GpuSyncBridge.boilSyncEvent(for: world)` returns `(event, value)` when `signaledValue > 0`; `Metal4GpuSyncBridge.recordRenderReadFence(on: world, event: context.frameEvent, value: context.frameIndex)` registers the reverse fence. Because `step_pipeline.cpp` uses **`wait_pending_async_only()`** at step entry (not `wait_pending_async()`), Boil emits **`[mtl4_queue waitForEvent:ext_ev value:ext_val]`** directly on the physics GPU queue with **zero CPU stall** whenever no CPU write mutates exported GPU buffers. Targeted CPU guards (`AirWakeGrid::wait_gpu_before_write()`, `MetalRuntime::buffer_contents()`, and `destroy_buffer()`) call `wait_if_buffer_externally_read(handle)` before mutating or freeing exported allocations, and `world.stateHash` (`World::state_hash()`) guards async reads automatically via `wait_if_pending_async_only()`. Note honestly that `WaterSolver::couple_bodies` triggers a CPU-side read/write on `m_buf_vel_a` (via `inject_3d_world_nudge`) whenever dynamic bodies splash into a 3D GPU water tank, so peak async overlap occurs when GPU compute domains run independently of per-substep CPU fluid injection. `Metal4RenderStats` reports both `usedDirectGpuBuffer` and `waitedOnBoilSyncEvent`.

## ProMotion `FixedTimestepClock` & Floating-Origin `PoseInterpolator`

Reference implementations: [FixedTimestepClock.swift](../../../swift/Sources/BoilMetal4/FixedTimestepClock.swift) and [PoseInterpolator.swift](../../../swift/Sources/BoilMetal4/PoseInterpolator.swift) (wired into [ShowcaseViewModel.swift](../../../swift/Sources/BoilShowcaseApp/ShowcaseViewModel.swift)).

- **`FixedTimestepClock(fixedDt:maxFrameDelta:maxSubstepsPerFrame:)`** (defaults `1/120`, `0.1`, `4`):
  - Single-owner accumulator driven by `clock.advance(nowSeconds: CACurrentMediaTime())`.
  - First call after `init` or `reset()` establishes baseline and returns `stepsToRun == 0, interpolationAlpha == 1.0`.
  - Clamps frame delta against `maxFrameDelta` and drops leftover accumulator beyond `maxSubstepsPerFrame` to eliminate spiral-of-death. Call `clock.reset()` on pause/resume, scene switch, checkpoint restore, or manual single-step.
- **`PoseInterpolator(initialCapacity:teleportSnapDistance:)`** (defaults: `256`, **`teleportSnapDistance: Float = .greatestFiniteMagnitude`**):
  - **High-speed aerospace/orbital default:** Auto-snapping is disabled by default because aerospace/orbital/reentry craft travel up to `7,500 m/s` (`62.5 m/tick` at 120 Hz). For ground games, explicitly opt in via `PoseInterpolator(teleportSnapDistance: 8.0)`.
  - **Catch-up spike capture:** During `FixedTimestepClock` catch-up loops (`tick.stepsToRun > 1`), capture only the **final 2 substeps** so intermediate snapshots are not wasted:
    ```swift
    for i in 0..<tick.stepsToRun {
    	try world.step(dt: clock.fixedDt, substeps: 1)
    	if i >= tick.stepsToRun - 2 {
    		try poseInterpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
    	}
    }
    ```
  - Generational handle map (`(UInt64(handle.generation) << 32) | UInt64(handle.index)`) survives `BodyStore` swap-remove without smearing unrelated bodies.
  - Shifts previous and current snapshots across camera cell moves via `prevCameraOrigin.relativeOffset(from: cameraOrigin)` and `currCameraOrigin.relativeOffset(from: cameraOrigin)`.
  - Uses shortest-arc `simd_slerp` (flips `q1` when `simd_dot(q0, q1) < 0`), snaps automatically on shape changes (or jumps `> teleportSnapDistance` when explicitly lowered), and writes straight into `MTLBuffer.contents()` via `writeInterpolated(into:cameraOrigin:alpha:)`.
  - Lifecycle: `captureInitial(world:cameraOrigin:)` on init/reset/teleport/Kepler warp/checkpoint restore; `captureAfterStep(world:cameraOrigin:)` on the final 2 fixed substeps; `snap()` after manual step or primary action; `invalidate()` to clear while retaining capacity.

## Floating-Origin Interstellar Camera

Implemented in [swift/Sources/BoilMetal4/FloatingOriginCamera.swift](../../../swift/Sources/BoilMetal4/FloatingOriginCamera.swift):

- Anchors `origin: WorldPos` on Boil's **4,096 m** `int64` cell lattice (`local ∈ [-2048, 2048)` m).
- Evaluates `eyePositionRelativeToOrigin()` and `viewMatrix()` purely around `origin` in FP32 — never multiplies absolute interstellar coordinates by `viewProj`.
- All world objects compute camera-relative positions in `f64` after integer cell subtraction (`pos.relativeOffset(from: camera.origin) -> SIMD3<Float>`), eliminating vertex/camera jitter even at **`10¹⁵ m`**.
- `projectionMatrix(aspect:)` targets Metal's **`[0, 1]` NDC depth range** (right-handed).
- Use `panOrigin(deltaLocal:)`, `orbit(deltaYaw:deltaPitch:)`, and `zoom(factor:)` (clamped to `[0.25, 50_000]` m).

## Offscreen Verification, Readback & Validation

Reference: `Metal4SceneRenderer.renderOffscreen(world:frame:width:height:)` in [swift/Sources/BoilMetal4/Metal4SceneRenderer.swift](../../../swift/Sources/BoilMetal4/Metal4SceneRenderer.swift):

1. Render into a `.private` `colorTexture` (usage `[.renderTarget, .shaderRead]`) and `.private` `.depth32Float` texture.
2. Allocate a `.storageModeShared` readback buffer sized with **256-byte row alignment**: `bytesPerRow = ((width * 4) + 255) & ~255`.
3. Open a second `MTL4ComputeCommandEncoder` for readback, emit `blitEnc.barrier(afterQueueStages: .fragment, beforeStages: .blit)`, and invoke `blitEnc.copy(sourceTexture: colorTex, ..., destinationBuffer: readback, destinationOffset: 0, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: totalBytes)`.
4. Attach `MTL4CommitOptions.addFeedbackHandler` signaling a `DispatchSemaphore`, call `queue.commit([cb], options:)`, call `recordSlotSignal(slot:)`, and wait on the semaphore. Inspect `feedback.error` and `gpuEndTime - gpuStartTime`.
5. Compute diagnostics (`Metal4OffscreenCapture`): `nonBackgroundPixelCount`, `distinctColorBuckets`, `meanLuminance`, `samplePixelRGBA` (BGRA byte order on `.bgra8Unorm`: `R=px[2], G=px[1], B=px[0], A=px[3]`).
6. Run Metal API validation during development or CI with `METAL_DEVICE_WRAPPER_TYPE=1 swift test` and `swift run BoilShowcaseApp --headless`.

## Shipping Bundle Integration: BoilMetallibLocator & Metal4PowerCoordinator

`BoilMetallibLocator` lives directly in **`Boil`** ([swift/Sources/Boil/](../../../swift/Sources/Boil/)), and `Metal4PowerCoordinator` lives in [swift/Sources/BoilMetal4/Metal4DeviceContext.swift](../../../swift/Sources/BoilMetal4/Metal4DeviceContext.swift):

- **`BoilMetallibLocator.locate(explicitPath:)`** checks `Bundle.main` first among automatic discovery paths (with explicit arg & `BOIL_METALLIB_PATH` overrides):
  1. Non-empty `explicitPath` (if readable)
  2. `BOIL_METALLIB_PATH` environment variable
  3. `Bundle.main.url(forResource: "boil", withExtension: "metallib")` *(shipping `.app` bundles always resolve their embedded slice first)*
  4. Up to 7 parent directories from `cwd`, `Bundle.main.bundleURL`, and `argv[0]` looking for platform-matched repo/build candidates (`dist/Boil.xcframework/macos-arm64/boil.metallib`, `dist/boil.metallib`, `.build/cmake-release/boil.metallib`, `.build/release/boil.metallib` on macOS; `ios-arm64/boil.metallib` on iPhone device; `ios-arm64-simulator/boil.metallib` on iOS Simulator).
- **Verify metallib loaded after init:** Missing or invalid `metallibPath` falls back softly to CPU without failing `BoilWorld(desc:)`. Always assert or log `try world.gpuStatus().libraryLoaded` immediately after creating a GPU-enabled `BoilWorld` so a misconfigured app bundle is caught loudly.
- **Local submodule vs. Release `.xcframework.zip` SwiftPM consumption:** This repo's `Package.swift` uses a local `.binaryTarget(name: "BoilC", path: "dist/Boil.xcframework")` suitable for submodule or monorepo checkouts after running `./tools/build_xcframework.sh`. External consumer apps that do not vendor Boil's C++ build can instead reference a versioned Release `Boil.xcframework.zip` via `.binaryTarget(name: "BoilC", url: ..., checksum: ...)` (carrying the exact same per-slice `boil.metallib` files inside `Boil.xcframework/<slice>/`).
- **`Metal4PowerCoordinator`:**
  - `recommendedProfile(thermalState:lowPowerMode:preferred:)`: preserves `.cpuOnly`, forces `.batterySaver` when Low Power Mode is on, maps `.critical → .cpuOnly`, `.serious → .batterySaver`, `.fair` downgrades `.performance → .balanced`, `.nominal → preferred`.
  - `apply(to: world, gpuRenderActive: true, preferredProfile:)`: calls both `world.setGpuRenderActive(...)` and `world.setPowerProfile(...)` so the C++ `ThermalGovernor` stays aligned with the Swift host.
  - `allows3DGpuWater(for: profile, lowPowerMode:)`: returns `true` only when `!lowPowerMode && (profile == .performance || profile == .balanced)`. If this flips at runtime, tear down/rebuild 3D water volumes into 2.5D shallow-water mode (matching `ShowcaseViewModel.applyPowerProfile`).

### Shipping & iOS 26 Checklist (Portable Baseline + `boil.metallib` Run Script)

1. **Portable Apple Silicon baseline:** Both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `./tools/build_xcframework.sh --ios` default to **`apple-m1`** (portable across **M1–M5 Macs and A14–A20 iOS devices** while runtime-probing `FEAT_WFxT` and `FEAT_SME2` on M4/M5/A19/A20 — preventing `SIGILL` on older chips). Pass `-DBOIL_TARGET_CPU=apple-m5` / `--cpu apple-m5` **only** for single-machine local benchmarks. Produces `macos-arm64`, `ios-arm64`, and `ios-arm64-simulator` slices with per-slice `boil.metallib`, all 3 C11 headers, and `module.modulemap`.
2. **Xcode Run Script build phase** (embeds the slice-matched `boil.metallib` across explicit `BOIL_XCFRAMEWORK_DIR`, sibling/local SwiftPM checkouts, and deep DerivedData `SourcePackages/artifacts/...` paths, failing loudly if missing):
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
3. Add `CADisableMinimumFrameDurationOnPhone = true` (`Bool`) to `Info.plist` on iPhone to unlock 60–120 Hz ProMotion `CADisplayLink` pacing.
4. Keep `preferredProfile: .balanced` (never force `.performance` on handheld iOS) and call `Metal4PowerCoordinator.apply(to: world, gpuRenderActive: true, preferredProfile: ...)` whenever thermal state or Low Power Mode changes.
5. **iOS Simulator Metal 4 boundary:** On iOS Simulator, Boil's C++ compute runtime (`src/L1_substrate/metal_runtime_internal.hpp`) compiles with **`BOIL_HAS_METAL4_SDK == 0`** (`sync_event == nil`, Metal 3.2 compute fallback inside `libboil.a`), while **`BoilMetal4` strictly requires physical Metal 4 hardware** (`device.supportsFamily(.metal4)` on macOS 26+ / iOS 26+).

# Boil Architecture & Apple Silicon Execution Reference

Dense engineering reference for Boil's C++20/C11 core, scheduling, thermal governance, SME2 kernels, Metal 4 compute library, and measured Apple M5 Max performance.

## 7-Layer Acyclic DAG & Module Boundaries

Enforced mechanically by `tools/check_architecture.py` (using `LAYER_RANK` from `0` to `9`):

```text
L7_api        (rank 8)  world_facade{,_ext,_v2}.cpp, boil_c_api{,_ext,_v2,_v3,_v4,_v5}.cpp
  └─ L6_world      (rank 7)  step_pipeline, domain_stage, ccd_stage, crater_stage, fem_rigid_coupling,
                             persistent_islands, relative_frame_projector, world_checkpoint{,_ext}, ejecta_pool
       ├─ L5_actors     (rank 6)  character | vehicle | ragdoll              (disjoint siblings)
       └─ L5_domains    (rank 5)  rigid | soft | terrain | fluid | fields    (disjoint siblings)
            └─ L4_spatial    (rank 4)  SpaceBroadphase (TLAS/BLAS), ManifoldCache (SwissTable), Narrowphase, SweptCcd, QueryEngine
                 └─ L3_matter     (rank 3)  SpacePos, ReferenceFrame, GravityField, orbital_rails, relativity, BodyStore, MaterialTable, exchange_buffers.hpp
                      └─ L2_geometry   (rank 2)  Primitives, box_box_sat_neon, GJK/EPA, BVH4, ConvexHull, TriangleMesh, HeightField, SphericalTerrain, SdfVolume, submerged_volume
                           └─ L1_substrate  (rank 1)  NEON/DQuat math, SME2 kernels, Hetero-FAC2 JobScheduler, ThermalGovernor, MetalRuntime
                                └─ L0_core       (rank 0)  platform, FrameArena, aligned buffers, telemetry
```

- **Strict rank rule:** Higher layers may only include strictly lower layers (or same-module headers). Public core headers (`boil/{platform,types,version,handles,units,result,desc}.hpp`) sit at rank `0`; full public headers (`boil.hpp`, `world.hpp`, `boil_c.h`, `boil_c_ext.h`, `boil_c_gpu.h`) sit at rank `9` and are implemented by `L7_api`.
- **Multi-header C11 ABI v2 (283 unique functions):** `boil_c.h` (`194` core) + `boil_c_ext.h` (`81` parity) + `boil_c_gpu.h` (`8` GPU interop), all exported by `module BoilC` in [include/boil/module.modulemap](../../../include/boil/module.modulemap) with 1:1 parity in `src/L7_api/boil_c_api{,_ext,_v2,_v3,_v4,_v5}.cpp`.
- **Zero L5 cross-edges:** `L5_domains` ↔ `L5_actors` is forbidden in both directions.
- **Zero sibling cross-edges:** Subdirectories inside `L5_domains/` (`rigid`, `soft`, `terrain`, `fluid`, `fields`) and inside `L5_actors/` (`character`, `vehicle`, `ragdoll`) cannot include each other.
- **Shaders:** Files under `shaders/` may only include other `shaders/` or `include/` headers.

## L3 Exchange Buffers & Sibling Isolation

Disjoint `L5_domains` exchange physical state exclusively through value-type buffers in [src/L3_matter/exchange_buffers.hpp](../../../src/L3_matter/exchange_buffers.hpp), routed by `L6_world`:

| Struct | Producer → Consumer | Key Fields |
| :--- | :--- | :--- |
| `ImpactEvent` | `rigid` → `terrain` (via `crater_stage`/`domain_stage`) | `world_point`, `normal`, `normal_impulse`, `kinetic_energy`, `footprint_radius`, `impactor_slot`, `terrain_slot`, `terrain_material` |
| `FluidWrench` | `fluid` → `BodyStore` / `soft` | `body_slot`, `submerged_fraction`, `dynamic_pressure`, `force` (`f64`), `torque` (`f64`) |
| `DirtyTerrainRegion` | `terrain` → `L6_world` → `SpaceBroadphase` | `terrain`, `shape`, `tile_x`, `tile_y`, `revision` |
| `EjectaSpawn` | `terrain` / ablation → `BodyStore` | `world_pos`, `velocity` (`f64`), `angular_velocity` (`f64`), `radius`, `mass`, `material` |
| `ThermalLoad` | `fluid` (Sutton-Graves heating) → `BodyStore` | `body_slot`, `heat_flux_w_m2`, `mach_number`, `ablated_mass_kg`, `surface_temp_k` |
| `ContactEvent` | `rigid` → callbacks / lazy materialization | `world_point`, `world_normal`, handles, `SubShapeId`, impulses, `dissipated_energy_j`, `penetration_depth`, `closing_speed`, `is_sensor`, `is_new` |
| `LocalSolverBody` | `RelativeFrameProjector` → `rigid` solver | Island-local `f32` `pos`, `vel`, `omega`, `grav_delta_v`, `rot`, `inertia_rot`, cached `world_inv_inertia`, `inv_mass`, `body_slot`, `motion_type`, `dof_mask` |
| `ConstraintEdge` | `L6_world` → `PersistentIslands` | `slot_a`, `slot_b`, `constraint_index` |
| `IslandSlice` | `PersistentIslands` → `solve_single_island` | Offsets/counts for bodies, contacts, constraints, `sleeping`, `origin_pos` (`SpacePos`), `origin_vel` (`f64`) |

## LOC Guardrails & Hermeticity Rules

- **Hard cap:** `1,000` LOC per file across `include/boil/`, `src/`, and `shaders/`.
- **Warning cap:** `800` LOC (`--fail-on-warnings` turns any file `> 800` LOC into a build failure).
- **Hermetic `include/boil/`:** Forbidden regexes include `<arm_neon.h>`, `<arm_sme.h>`, `<Metal/`, `<Foundation/`, `#import`, `@interface`, `@protocol`, and `#include "L[0-7]_`.
- **Apple Silicon exclusive:** Forbidden tokens include `JPH_USE_{SSE,SSE4_1,SSE4_2,AVX,AVX2,AVX512,VSX,RVV,DX12,VK,WGPU}`, `JPH_PLATFORM_{WINDOWS,LINUX,ANDROID,WASM,BLUE}`, `_WIN32`, `__x86_64__`, `__SSE2__`, `__AVX2__`, and any `Jolt/` directory under `--strict-no-legacy`.
- **Compile discipline (`CMakeLists.txt`):** C++20 / ObjC++20 (`-fobjc-arc` on `.mm`), `-mcpu=apple-m1` portable default in both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `tools/build_xcframework.sh` (M1–M5 / A14–A20 with runtime probes for `FEAT_WFxT` and `FEAT_SME2`; pass `-DBOIL_TARGET_CPU=apple-m5` / `--cpu apple-m5` only for single-machine local benchmarks), `-Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti -ffp-contract=off` (`BOIL_DETERMINISTIC_FP=ON`), ThinLTO in Release (`-O3 -flto=thin`).

## StepPipeline Execution Order

From `run_step()` in [src/L6_world/step_pipeline.cpp](../../../src/L6_world/step_pipeline.cpp) and `step_domains_and_actors()` in [src/L6_world/domain_stage.cpp](../../../src/L6_world/domain_stage.cpp), per substep (`dt_sub = dt / substeps`):

1. **Budget & guards:** `thermal.evaluate_budget(power_profile, gpu_render_active)` updates `step_allow_all_cores`, broadphase step hints, `ejecta_pool.begin_step()`, and `FrameActiveWindowGuard`.
2. **Pre-step Verlet kick & frame sync:** `sync_frame_attached_bodies()` → `pre_integrate_and_kick_verlet(core, dt_sub)` → wake flood-fill across contacting bodies → collect active `ConstraintEdge`s (plus ground-anchored joint list).
3. **Broadphase (TLAS/BLAS):** `core.broadphase.find_overlapping_pairs(...)` over `f64` sector TLAS and local `f32` 4-wide NEON BLAS (strict static/dynamic separation).
4. **Narrowphase & SwissTable `ManifoldCache`:** Generate/update 4-point contact manifolds backed by the 64-shard SwissTable cache; filter sensors/ablation candidates.
5. **Persistent islands & `RelativeFrameProjector`:** `core.islands.build_from_keys(...)` → propagate wakes → `integrate_free_singletons_fast(...)` → partition into large (`>= kLargeIslandContactThreshold`) vs small islands. Ground-anchored, `Pulley`, and `RackAndPinion` islands project with `origin_vel = 0`; others project into island-local `(origin_pos, origin_vel)`.
6. **4-wide NEON AoSoA solver:** `LargeIslandSplitter` + radix sort/coloring + `ContactSolver::compile` (`CompiledContactConstraint`, 320 B) → fused warm-start + PGS/TGS velocity passes (interleaved with `ConstraintSolver` when joints exist) → position passes → writeback impulses/impacts and swap `manifold_cache`.
7. **Post-solve CCD, frames & contacts:** If any active body uses `MotionQuality::LinearCast`, run `apply_ccd_and_positions` + `DQuat` slerp rollback for partial TOI; otherwise apply staged `pos_deltas`. Advance `ReferenceFrame` tree → `sync_frame_attached_bodies` → `finish_free_body_verlet_kicks`. Defer contact event materialization when `substeps == 1 && !do_thermal && !any_auto_ablation`. Update sleep timers, check joint breakage, route deduplicated `ImpactEvent`s to deformable terrain + SDF carving, and sync active broadphase bounds.
8. **Actors & deferred Metal 4 GPU batch (`step_domains_and_actors`):**
   - `CharacterVirtual` batch (frame sync + water submersion buoyancy/drag + parallel `update_batch`).
   - **Open ONE deferred GPU batch:** `core.metal->begin_deferred_batch()` (when `core.metal != nullptr && budget.allow_gpu_offload`).
   - **Soft / Hair / FEM:** Step awake CPU soft bodies (parallel deferred-pin reconciliation when `>= 2` bodies and `>= 256` verts), enqueue GPU soft bodies (`>= max(gpu_vertex_threshold, budget.soft_gpu_threshold)` with zero pins), soft-soft & soft-rigid collisions + local `enforce_floor_cpu()`, step `HairSim` (CPU or GPU), step & couple `fem_solids`.
   - **Fluid:** Step `WaterSolver` instances and `AirSolver` (enqueueing Metal 4 compute dispatches into the same open batch).
   - **Flush ONCE:** `core.metal->flush_deferred_batch()` submits accumulated disjoint-domain Metal 4 compute work in a single command buffer / wait. When `core.async_gpu_step && is_final_substep` is true on the native Metal 4 path (`step_pipeline.cpp` → `domain_stage.cpp`), it calls **`flush_deferred_batch_async()`** instead so the final substep overlaps rendering via `MTLSharedEvent` while earlier substeps remain synchronous for deterministic inter-substep CPU coupling.

## Ring-Buffered 3-Slot L1 `MetalRuntime` & Async Barriers

Split across [metal_runtime.hpp](../../../src/L1_substrate/metal_runtime.hpp), [metal_runtime_internal.hpp](../../../src/L1_substrate/metal_runtime_internal.hpp), [metal_runtime.mm](../../../src/L1_substrate/metal_runtime.mm), and [metal_runtime_interop.mm](../../../src/L1_substrate/metal_runtime_interop.mm):

- **3-slot in-flight ring (`kInFlightSlots = 3`):** Each slot owns its own `MTL4CommandAllocator`, per-slot push-constant `MTLBuffer` (`kInitialPushBytes = 1 MiB`, 256-byte aligned), and `slot_signal_values[slot]`. `acquire_ring_slot` waits on `sync_event` with `kEventWaitTimeoutMS = 5000` before resetting that slot's allocator.
- **Ref-counted feedback container (`BoilFeedbackState`):** Objective-C object retained by Metal 4 commit feedback blocks so runtime teardown can never dereference a freed `MetalRuntime::Impl`. Tracks per-slot completion values, GPU durations, and recorded async errors.
- **Monotonic buffer `allocation_id`:** Every `create_shared_buffer` assigns a strictly increasing `allocation_id` returned by `retain_native_buffer(...)` (`+1` CF ownership via `CFBridgingRetain`) so external renderers detect reallocations reliably.
- **Non-blocking GPU-side read fence & targeted CPU barriers:** `step_pipeline.cpp` calls **`wait_pending_async_only()`** at `run_step()` entry (never `wait_pending_async()`), so a registered `setGpuReadFence` executes on the **GPU** via **`[mtl4_queue waitForEvent:ext_ev value:ext_val]`** (tracked by `external_read_gpu_wait_count` / `external_read_gpu_waited_value`) with **zero CPU stall** when no CPU write mutates exported GPU buffers. Targeted CPU write guards call `wait_pending_async_only()` + **`wait_if_buffer_externally_read(handle)`** only when touching an exported buffer (`AirWakeGrid::wait_gpu_before_write()` on `clear` / `set_origin` / CPU writes, `MetalRuntime::buffer_contents()`, and `destroy_buffer()`). Full `wait_pending_async()` still guards checkpoint export/import and `wait_gpu_idle()`, while `World::state_hash()` (`world.stateHash`) guards async reads automatically via `wait_if_pending_async_only()`.
- **Final-substep async rule:** `step_domains_and_actors(..., allow_async_flush: core.async_gpu_step && is_final_substep)` only uses `flush_deferred_batch_async()` on the final substep; on Metal 3 / simulator it falls back synchronously and returns the current `sync_value`.

> Note: Terrain GPU shockwave/erosion (`terrain_metal4.cpp`) and lazy readback sites flush an active deferred batch when they need immediate CPU visibility, then reopen it if it was active.

## Apple Silicon P/E-Core Hetero-FAC2 Scheduling

Implemented in [src/L1_substrate/job_scheduler_hetero.hpp](../../../src/L1_substrate/job_scheduler_hetero.hpp) and `job_scheduler.cpp` — zero hardcoded core counts:

- **Runtime probe (`HardwareTopology::probe()`):** Reads `hw.perflevel0.physicalcpu`, `hw.perflevel1.physicalcpu`, `hw.perflevel*.l2cachesize`, `hw.memsize`, and `hw.perflevel*.name` (`PerfTierNames::is_super_plus_perf` distinguishes M5 `Super`+`Performance` from `P`+`E` clusters).
- **QoS mapping:** Performance pool runs at `QOS_CLASS_USER_INTERACTIVE` (latency-critical `NSActivity` token via `acquire_latency_activity()`); efficiency pool runs at `QOS_CLASS_UTILITY` for background work or bursts to `QOS_CLASS_USER_INITIATED` when all-core fanout is active.
- **Hetero-FAC2 weighted factoring:** Tracks live E-to-P execution ratio `rho = clamp(t_E / t_P, 1.0, 4.0)` via lock-free EMA (`kDefaultHeteroRho = 1.5`, `kHeteroEmaAlpha = 0.2`, min sample `5,000 ns`). Effective cores: `P_eff = P_P + P_E / rho`.
  - Chunk sizes: `C_P(R) = max(min_P, ceil(R / (alpha * P_eff)))`, `C_E(R) = max(min_E, ceil(R / (alpha * rho * P_eff)))` (`alpha = 2` high variance, `1` uniform).
  - **E-core tail cutoff:** E-cores stop stealing when `R <= ceil(P_P * (rho * min_chunk_E + wake_items))`, preventing slow-tail stragglers from delaying the barrier.
- **All-core fanout gate (`allow_all_core_fanout`):** Dual-pool fanout is enabled **only** when `mode == Performance && !low_power_mode && (thermal == Nominal || thermal == Fair)`. Even then, `should_use_all_cores_items` enforces `N >= ceil(P_P * min_work_per_p_core * (P_eff / (P_eff - P_P)))` (and `should_use_all_cores_time` checks `T_P > wake_oh_us * mult`).
- **ARM64 wait primitives:** Uses `yield` spin (`16` iterations) transitioning to monitor-armed `ldxr` + `wfe` / `FEAT_WFxT` `wfet` (raw `.inst 0xd5031000` gated on `hw.optional.arm.FEAT_WFxT`) + `dsb ishst; sev` — zero lost wakeups and minimal idle burn.

## ThermalGovernor & PowerProfile Matrix

Exact rules from `compute_adaptive_budget()` in [src/L1_substrate/thermal_governor.hpp](../../../src/L1_substrate/thermal_governor.hpp) (queried live from `NSProcessInfo.thermalState` and `isLowPowerModeEnabled`):

| `PowerMode` | `ThermalLevel` / LPM | `rigid_gpu_threshold` | `soft_gpu_threshold` | `fluid_grid_max_dim` | Solver (`v/p`)* | `allow_sme2` | `prefer_ecores_for_light` | `allow_all_core_fanout` |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `Performance` | `Nominal` | `6,000` | `3,000` | `128` | `12v / 3p` | yes | no | **yes** |
| `Performance` | `Fair` | `10,000` | `5,000` | `64` | `12v / 3p` | yes | no | **yes** |
| `Performance` | `Serious` | `20,000` | `12,000` | `32` | `12v / 3p` | yes | yes | no |
| `Balanced` *(default)* | `Nominal` / `Fair` | `10,000` | `5,000` | `64` | `12v / 3p` | yes | yes | no |
| `Balanced` | `Serious` | `20,000` | `12,000` | `32` | `12v / 3p` | yes | yes | no |
| `BatterySaver` | `Nominal` | `20,000` | `12,000` | `32` | `10v / 2p` | yes | yes | no |
| `BatterySaver` | `Fair` / `Serious` | `20,000` | `12,000` | `32` | `8v / 2p` | yes | yes | no |
| Non-`CpuOnly` + `low_power_mode` | Non-`Critical` | `>= 20,000` | `>= 12,000` | `32` | *(mode)* | yes | yes | no |
| `CpuOnly` or `Critical` | Any | disabled (`MAX`) | disabled (`MAX`) | `0` (2.5D) | `12v / 3p`† | no (`Critical`) | yes | no |

- **Headless / cold-GPU guard (`gpu_render_active == false`):** Doubles both `rigid_gpu_threshold` and `soft_gpu_threshold` to avoid waking a power-gated GPU (`~2 mW` asleep). Under `BatterySaver && (low_power_mode || Serious)` with `gpu_render_active == false`, GPU offload is disabled outright.
- *Solver quality default:* `12v / 3p` stays deterministic across live thermal states in `CpuOnly`/`Balanced`/`Performance`. Set `ThermalGovernor::scale_solver_iters_thermally = true` to opt into dynamic downgrades (`Nominal: 12v/3p`, `Fair: 8v/2p`, `Serious/LPM/BatterySaver: 6v/1p`, `Critical: 4v/1p`).
- †In `BatterySaver` + `Critical` (non-thermal-scaled branch), solver drops to `6v / 1p` while `allow_gpu_offload = false`.

## SME2 FMOPA & Apple Silicon SLC Residency

- **SME2 (`src/L1_substrate/sme2_kernels.hpp`, `sme2_kernels.cpp`):** Probed once via `hw.optional.arm.FEAT_SME2` (`hw.optional.arm.sme_max_svl_b == 64` on M4/M5). `kSme2MinDim = 64`: `gemm_f32`, `gemm_f32_strided`, `syrk_f32`, and Schur complements inside `spd_solve_blocked_f32` dispatch to `__arm_locally_streaming` 16×16 `FMOPA` ZA tiles (`32×32` register-blocked across `za0..za3`) only when `m, n, k >= 64`; smaller problems execute blocked 4×4 NEON FMA. Disabled automatically at `ThermalLevel::Critical`. Currently these kernels are **substrate-level only** (`L1`, verified by `tests/test_L1_math.cpp` and not yet dispatched inside `L2–L6`), preserving bit-exact cross-chip M1–M5 determinism.
- **SLC-sized hot working sets (12–36 MB Apple Silicon System Level Cache):**

| Data Structure | Element Layout | Grid / Count | Exact Footprint |
| :--- | :--- | :--- | ---: |
| `WaterSolver` 3D GPU grid | `2 × half4` (vel) + `3 × half` (`div, p0, p1`) = `22 B/voxel` | `64³` (`262,144`) | **`5.5 MiB`** |
| `WaterSolver` 3D GPU grid | `22 B/voxel` | `128×64×128` (`1,048,576`) | **`22.0 MiB`** |
| `AirWakeCell` single vel field | `half4` (`8 B/voxel`, `static_assert` size & align `8`) | `64³` (`262,144`) | **`2.0 MiB`** |
| `AirWakeGrid` full GPU buffers | `2 × half4` (vel) + `3 × half` (`div, p0, p1`) = `22 B/voxel` | `64³` (`262,144`) | **`5.5 MiB`** |
| `CompiledContactConstraint` | `alignas(16)`, `static_assert == 320` (`contact_solver.hpp:127`) | per contact manifold | **`320 B`** |

*(Note: `benchmarks/power_battery_report.md` references an earlier `288 B` figure; the current verified struct size in `src/L5_domains/rigid/contact_solver.hpp:127` is **`320 B`**.)*

## Metal 4 Compute Shaders & Kernel Inventory

All **6** `.metal` shader files under `shaders/` (plus shared `shaders/boil_common.h`) declare **31** `kernel void boil_*` compute kernels, compiled via `xcrun -sdk <sdk> metal -std=metal3.2 -O2` and linked into `boil.metallib`:

| Shader File | Count | Exact Kernel Names |
| :--- | :---: | :--- |
| `shaders/boil_rigid_batch.metal` | 10 | `boil_rigid_clear_grid`, `boil_rigid_integrate_and_hash`, `boil_rigid_scan_local`, `boil_rigid_scan_blocks`, `boil_rigid_scan_add`, `boil_rigid_scatter`, `boil_rigid_sort_buckets`, `boil_rigid_count_contacts`, `boil_rigid_jacobi_collide`, `boil_rigid_unsort` |
| `shaders/boil_air_metal4.metal` | 6 | `boil_air3d_diffuse_fp16`, `boil_air3d_vorticity_advect_fp16`, `boil_air3d_divergence_fp16`, `boil_air3d_jacobi_pressure_fp16`, `boil_air3d_project_fp16`, `boil_air3d_curl_fp16` |
| `shaders/boil_xpbd_hair.metal` | 5 | `boil_xpbd_predict`, `boil_xpbd_edge_batch`, `boil_xpbd_bend_batch`, `boil_xpbd_finalize`, `boil_hair_step_strand` |
| `shaders/boil_terrain_metal4.metal` | 4 | `boil_terrain_shockwave_batch`, `boil_terrain_thermal_erosion`, `boil_terrain_thermal_erosion_2iter`, `boil_sdf_carve_sphere_batch` |
| `shaders/boil_water_metal4.metal` | 4 | `boil_water3d_advect_fp16`, `boil_water3d_divergence_fp16`, `boil_water3d_jacobi_pressure_fp16`, `boil_water3d_project_fp16` |
| `shaders/boil_smoke.metal` | 2 | `boil_smoke_fma_f32`, `boil_smoke_integrate_fp16` |

- **Additional render-interop kernel:** `swift/Sources/BoilMetal4/Metal4Shaders.swift` embeds `boil_m4_build_heightfield_mesh` (MSL 4.0, compiled at runtime via `MTL4Compiler`) to convert heightfield / shallow-water scalar buffers into 48-byte colored mesh vertices directly on the GPU.
- **`boil.metallib` loading chain:** CMake writes `.build/cmake-release/boil.metallib` (using `.build/cmake-release` avoids colliding with SwiftPM's `.build/release`); `tools/build_xcframework.sh` embeds per-slice `boil.metallib` inside `dist/Boil.xcframework/<slice>/boil.metallib` and copies the macOS slice to `dist/boil.metallib`. In Swift, `BoilMetallibLocator` lives directly in `Boil` and checks `Bundle.main` first (ahead of repo/workspace directory walks, with explicit path / `BOIL_METALLIB_PATH` overrides).
- **Runtime SDK boundary:** C++ `src/L1_substrate/metal_runtime.mm` uses native Metal 4 (`MTL4*`) when `!TARGET_OS_SIMULATOR` on macOS 26+ / iOS 26+ (with Metal 3.2 fallback inside the C++ compute runtime for simulator/older SDK slices). `Package.swift` sets `.macOS(.v15)` / `.iOS(.v18)` for `Boil` + `BoilC` (so macOS 15+ / iOS 18+ packages link `Boil` directly without manifest conflicts), while `BoilMetal4`, `BoilExemplars`, and `BoilShowcaseApp` gate Metal 4+ APIs with `@available(macOS 26.0, iOS 26.0, *)` and contain zero Metal 3 code.

## Measured M5 Max Performance & Power/Battery Guidance

From [benchmarks/boil_vs_jolt_report.md](../../../benchmarks/boil_vs_jolt_report.md) (Apple M5 Max: 6 Super + 12 Performance, 40-core GPU, 48 GiB UMA, SME2 `svl=64 B`, Apple Clang 21, `-O3 -flto=thin -mcpu=apple-m5`) and [benchmarks/power_battery_report.md](../../../benchmarks/power_battery_report.md) (physics-subsystem estimates only):

- **Head-to-head (200 steps @ 60 Hz, 18 cores, `12v/3p` unnerfed):** `Pyramid` (1,240 boxes) **`0.687 ms`** (2.95× vs Jolt `f64`), `ConvexVsMesh` (1,764 mixed / 20k tris) **`0.207 ms`** (1.83×), `HighSpeed` (5,000 `LinearCast` @ 250 m/s, `out50=0`) **`0.612 ms`** (2.19×), `CharacterVirtual` (100 chars) **`0.337 ms`** (2.72×), `SpaceOrbital1000` (`10¹⁵ m`) **`0.116 ms`** (`0.000e+00 m` drift).
- **Bit-exact cross-topology scaling:** `1T`, `6T` (`2P+4E` eq.), `8T` (`4P+4E` eq.), and `auto` (`18T`) produce identical FNV-1a state hashes (`0xf020ab301b09954d` `Pyramid`, `0x27bddb10a0998293` `HighSpeed`); `6T` finishes both in `< 1 ms` (`0.678 ms` / `0.850 ms`).
- **120 Hz budget (`< 4.0 ms` target):** All 5 `boil_driftfall_2x` pillars pass; `P5_Fleet32_Soak600` (528 dynamic + 513 static bodies) hits **`p95 = 0.380 ms`** (10.5× headroom).
- **Cruel & Metal 4 scale:** `C5_MultiPhysicsAll` (`1M` water + `262k` air + `400` floaters + `16k` cloth + `100` chars + `500` orbital) **`2.276 ms`**; `C6_Metal4Rigid500k` **`2.256 ms`**; `Metal4Water1M` (`128×64×128`) **`0.544 ms`** (`0.367 ms` GPU); `Metal4Air262k` (`64³`) **`0.188 ms`** (`0.039 ms` GPU).
- **Race-to-sleep:** Finishing a 1,240-box pyramid in `~1.1 ms` (vs `4.1 ms` baseline) keeps Apple Silicon cores parked at `0 mW` for **`> 93%`** of a 16.67 ms 60 Hz frame.

| Regime | A19 Pro / A20 Pro (iOS, 60 Hz) | MBA M4/M5 · MBP M5 · M5 Max (macOS, 60 Hz) |
| :--- | :--- | :--- |
| **Light Nominal** (`< 500` rigids, CPU NEON, GPU asleep) | `0.15–0.30 W` (`~1.0–1.9%/hr`) | `0.15–0.30 W` (`0.2–0.6%/hr`) |
| **Rich Nominal** (`~1.2k` rigids + joints + craters, GPU asleep) | `0.40–0.75 W` (`~2.5–4.7%/hr`) | `0.35–0.65 W` (`0.4–1.2%/hr`) |
| **Rich Nominal + `64³` Water/Air + Cloth** (warm GPU) | `0.95–1.65 W` (`~6.0–10.3%/hr`) | `2.0–3.8 W` (`2.0–7.1%/hr`, `C5` tier on macOS) |
| **Maxxed-Out** (`Balanced`-governed on iOS / `C5` + `250k–500k` GPU rigids on macOS) | `1.6–2.4 W` (`~10–15%/hr`; uncapped `3.5–6.5 W` throttles in 2–5 min) | `9–22 W` (`12–30%/hr`; `18–38 W` at 120 Hz) |

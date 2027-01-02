# AGENTS.md

Contributor and coding-agent contract for **Boil** — a standalone Apple Silicon (`arm64` macOS / iOS) C++20, pure C11 ABI, Swift 6, and Metal 4+ physics engine.

> **Canonical 10/10 Apple Silicon Integration Choice:** Link the Swift 6 `Boil` package over `BoilC` (`Boil.xcframework`, **279/279** pure C11 ABI v2 functions — never Swift/C++ interop), drive a single-owner `BoilWorld` with `FixedTimestepClock` + floating-origin `PoseInterpolator`, write 80-byte instances directly into triple-buffered `MTLStorageModeShared` buffers, keep `world.step()` **synchronous by default** (opting into bidirectional `MTLSharedEvent` async GPU handoff via `Metal4DeviceContext(world:)` + `setAsyncGpuStep(true)` + `Metal4DomainGpuBuffer.acquire` **only** when shading GPU-resident 3D FP16 water, 3D air wake, or GPU hair `pos_x/y/z`), and read [skills/boil/SKILL.md](skills/boil/SKILL.md) first (progressive disclosure — do not load every file in `skills/boil/references/` up front; jump only to the section and exemplar matching your task).

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| `include/boil/` | Hermetic C++20 public headers (`boil.hpp`, `world.hpp`, `desc.hpp`, `handles.hpp`, `platform.hpp`, `result.hpp`, `types.hpp`, `units.hpp`), pure C11 ABI v2 (`boil_c.h`, `boil_c_ext.h`, `boil_c_gpu.h`), `module.modulemap` |
| `src/L0_core/` | Handles, `Result`, units, `FrameArena`, aligned buffers, telemetry |
| `src/L1_substrate/` | NEON/`DQuat`/SME2 math, Hetero-FAC2 P/E `JobScheduler`, `ThermalGovernor`, `MetalRuntime` |
| `src/L2_geometry/` | Primitives, GJK/EPA, NEON box SAT, BVH4, `ConvexHull`, `TriangleMesh`, `HeightField`, `SphericalTerrain`, `SdfVolume`, submerged volume |
| `src/L3_matter/` | `SpacePos`, `ReferenceFrame`, `GravityField`, orbital rails, relativity, SoA `BodyStore`, `MaterialTable`, cross-domain `exchange_buffers.hpp` |
| `src/L4_spatial/` | Two-level `SpaceBroadphase` (TLAS/BLAS), SwissTable `ManifoldCache`, narrowphase, `SweptCcd`, `QueryEngine` |
| `src/L5_domains/` | Disjoint physics domains: `rigid`, `soft`, `terrain`, `fluid`, `fields` |
| `src/L5_actors/` | Disjoint actor controllers: `character`, `vehicle`, `ragdoll` |
| `src/L6_world/` | `WorldCore`, `StepPipeline`, `PersistentIslands`, `RelativeFrameProjector`, CCD/crater/FEM-coupling stages, BCK1 checkpoints |
| `src/L7_api/` | C++20 facade (`world_facade{,_ext,_v2}.cpp`) and C11 ABI v2 (`boil_c_api{,_ext,_v2,_v3,_v4,_v5}.cpp`) |
| `shaders/` | 6 Metal compute shader files (31 `kernel void boil_*` kernels) + `boil_common.h` compiled to `boil.metallib` |
| `swift/Sources/Boil/` | Idiomatic Swift 6 wrapper over `BoilC` (279/279 functions: `BoilWorld`, `WorldPos`, `BoilMetallibLocator`, shapes, joints, space/fields, terrain/fluids, soft/actors, queries/interop) |
| `swift/Sources/BoilMetal4/` | Pure Metal 4+ renderer & interop blueprint (`Metal4DeviceContext`, `Metal4SceneRenderer`, `Metal4Shaders`, `Metal4GpuInterop`, `FixedTimestepClock`, `PoseInterpolator`, `FloatingOriginCamera`, `ProceduralMeshes`) |
| `swift/Sources/BoilExemplars/` | 8 runnable end-to-end Swift 6 + Metal 4+ exemplars (`BoilExemplarRegistry`) |
| `swift/Sources/BoilShowcaseApp/` | Interactive macOS/iOS SwiftUI + `CAMetalLayer` showcase app and `--headless` CLI verifier |
| `swift/Tests/BoilTests/` | Swift 6 wrapper, exemplar, and Metal 4 offscreen verification tests |
| `skills/boil/` | Progressive-disclosure agent skill (`SKILL.md`, `references/*.md`, `examples/*.swift`) |
| `tests/` | C++ unit, collision-matrix, audit-regression, determinism, checkpoint, and C11 ABI tests |
| `benchmarks/` | `boil_bench`, `boil_cruel_stress`, `boil_driftfall_2x`, and M5 Max / power reports |
| `examples/` | `hello_boil.cpp`, `hello_boil_c.c`, and `blood_showcase/` |
| `tools/` | `check_architecture.py`, `check_invariants.py`, `build_xcframework.sh`, `verify_local.sh` |

## Non-Negotiable Engineering Invariants

1. **7-layer acyclic DAG:** Higher layers may only include strictly lower layers (`L0_core < L1_substrate < L2_geometry < L3_matter < L4_spatial < L5_domains < L5_actors < L6_world < L7_api`). Zero upward edges, zero include cycles, zero `L5_domains` ↔ `L5_actors` cross-edges, and zero sibling cross-edges inside `L5_domains/` or `L5_actors/`. Couple disjoint domains strictly through `src/L3_matter/exchange_buffers.hpp` orchestrated by `L6_world`.
2. **File size caps:** Every file under `include/boil/`, `src/`, and `shaders/` must be **<= 800 LOC** (warning threshold; `--fail-on-warnings` fails CI) and strictly **<= 1,000 LOC** (hard cap).
3. **Hermetic public headers:** Headers under `include/boil/` must never include `<arm_neon.h>`, `<arm_sme.h>`, `<Metal/...>`, `<Foundation/...>`, `#import`, Objective-C `@interface`/`@protocol`, or internal `"L0_..."`–`"L7_..."` headers.
4. **Apple Silicon exclusive:** ARM64 macOS / iOS only. Zero legacy non-Apple platform/SIMD/graphics tokens and zero `Jolt/` directory.
5. **Library compiler & style contract:**
   - C++20 / ObjC++20 (`-fobjc-arc` on `.mm`), `-mcpu=apple-m1` portable default in both `CMakeLists.txt` (`BOIL_TARGET_CPU`) and `tools/build_xcframework.sh` (M1–M5 / A14–A20 with runtime WFxT & SME2 probes; use `apple-m5` only for single-machine local benchmarks), `-fno-exceptions -fno-rtti -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`.
   - Every file under `include/boil/`, `src/`, `shaders/`, and `swift/` carries `SPDX-License-Identifier: MIT`.
   - Match surrounding indentation (tabs in C++/Swift files; no globbing in `CMakeLists.txt` — add every new source/shader/test explicitly).
6. **Pure C11 ABI v2 parity:** `include/boil/boil_c.h` (`BOIL_C_ABI_VERSION == 2u`, 194 core) + `include/boil/boil_c_ext.h` (77 parity) + `include/boil/boil_c_gpu.h` (8 GPU interop) = **279 unique `boil_*` functions** must remain pure C11 outside `#ifdef __cplusplus`, with 100% 1:1 implementation parity in `src/L7_api/boil_c_api{,_ext,_v2,_v3,_v4,_v5}.cpp` and 279/279 Swift bindings in `swift/Sources/Boil/*.swift`. `BoilMetallibLocator` lives directly in `Boil` (checking `Bundle.main` first!).
7. **Swift 6 + Metal 4+ ONLY:** `Package.swift` sets the platform floor to `.macOS(.v15)` / `.iOS(.v18)` with `swiftLanguageModes: [.v6]` so `Boil` + `BoilC` link natively from macOS 15+ / iOS 18+ packages (such as Driftfall `next`) with zero `@available` guards, while `BoilMetal4` / `BoilExemplars` / `BoilShowcaseApp` are strictly gated with `@available(macOS 26.0, iOS 26.0, *)` and remain pure Metal 4+ ONLY. Swift targets using `BoilC` must declare `.linkedLibrary("c++")`. Use **Metal 4+ exclusively** (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4Compiler`, `MTL4RenderCommandEncoder`, `MTL4ComputeCommandEncoder`, `MTLResidencySet`) — batch residency mutations via `context.commitResidencyIfNeeded()` before `queue.commit(...)`, and never introduce legacy Metal 3 command encoders or `MTKView`.
8. **Determinism:** Preserve bit-exact replay across thread counts — never depend on unordered container iteration, thread scheduling order, or implicit FP contraction in simulation paths.

## Build, Test, Lint & Packaging Commands

```bash
# 0. One-command full local verification on Apple Silicon
#    (architecture, invariants, CMake/CTest, strict C11 header compile, XCFramework
#     — all 3 slices by default when iphoneos SDK is installed; pass --macos-only for fast loop —
#     METAL_DEVICE_WRAPPER_TYPE=1 swift test, Release headless showcase, live skill
#     recipes, and external SwiftPM consumer smoke test)
./tools/verify_local.sh

# 1. Configure & build C++20 library, Metal shaders, tests, benchmarks, and examples
#    Use .build/cmake-release to avoid colliding with SwiftPM's .build/release directory!
#    Pass -DBOIL_TARGET_CPU=apple-m5 only for single-machine local benchmarks (use apple-m1 for portable builds).
cmake -B .build/cmake-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBOIL_TARGET_CPU=apple-m5
cmake --build .build/cmake-release -j

# 2. Run C++ test suite + strict architecture check via CTest
ctest --test-dir .build/cmake-release --output-on-failure

# 3. Run full architecture & invariant gates
python3 tools/check_architecture.py --strict-no-legacy --fail-on-warnings
python3 tools/check_invariants.py --suite all

# 4. Rebuild XCFramework (required only when C++ library or C11 ABI changes)
#    Defaults to portable --cpu apple-m1 (M1–M5 / A14–A20; runtime WFxT & SME2 probes).
./tools/build_xcframework.sh          # macOS arm64 only (fast inner loop, --cpu apple-m1)
./tools/build_xcframework.sh --ios    # macOS + iOS + iOS Simulator slices (--cpu apple-m1)

# 5. Build, test, and run headless Metal 4 verification in Swift 6
swift build -Xswiftc -warnings-as-errors
METAL_DEVICE_WRAPPER_TYPE=1 swift test
swift run BoilShowcaseApp --headless
swift run BoilShowcaseApp --headless --exemplar ocean-hydrodynamics --steps 120

# 6. Benchmarks
./.build/cmake-release/boil_bench --scene=all --metallib=.build/cmake-release/boil.metallib
./.build/cmake-release/boil_cruel_stress --scene=all --metallib=.build/cmake-release/boil.metallib
./.build/cmake-release/boil_driftfall_2x --metallib=.build/cmake-release/boil.metallib
```

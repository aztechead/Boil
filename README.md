# Boil

**Standalone Apple-Silicon Physics Engine (M4 / M5 / A19 / A20 — macOS & iOS)**

Boil is a standalone, modular, power-aware C++20 + native Metal 4 physics engine designed exclusively for modern Apple Silicon devices. It ships with a hermetic C++20 public API (`include/boil/boil.hpp`), a stable C11 ABI (`include/boil/boil_c.h`) consumable from Swift, Blood, Rust, Zig, or C, and a SwiftPM `Boil.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator`).

---

## Core Capabilities

1. **Out-of-the-Box Space Physics & Big Worlds:**
   - Interstellar `WorldPos` / `SpacePos` (`int64` 4,096 m cells + `f64` local residual → ±3.7×10²² m with sub-millimeter local separation).
   - Full 64-bit **`DQuat`** rotations (22.7 pm drift on a rotating 6,371 km Earth vs. 22 cm in FP32) and hierarchical **`ReferenceFrame`** kinematics (Coriolis, centrifugal, Euler acceleration, cycle rejection, inertial-conserving rebasing).
   - Two-level Space Broadphase (`f64` sector TLAS + local `f32` 4-wide NEON BLAS, strict static/dynamic separation) and **automatic relative-frame island solving** (`f64 → local f32 NEON → f64` writeback).
   - Pluggable `GravityField` (uniform, planetary radial $GM/r^2$, multi-body N-body, tidal acceleration).
2. **Power-Aware Adaptive Hybrid Execution (Apple Silicon M4/M5/A19/A20):**
   - Pure ARM64 NEON SoA CPU core by default (`< 10k` rigid bodies, `< 5k` soft verts, local craters) with P-core (`USER_INTERACTIVE`) / E-core (`UTILITY`) QoS scheduling — zero cold GPU wake on light scenes.
   - Native **Metal 4** compute backend (`MTL4CommandQueue` / `MTL4ComputeCommandEncoder` / `MTLResidencySet`, automatic Metal 3.2 fallback) with FP16 + threadgroup halo tiles sized for Apple Silicon System Level Cache (12–36 MB) and live `NSProcessInfo.thermalState` + Low Power Mode scaling.
   - Surgical **SME2 `FMOPA`** (16×16 ZA matrix tiles) reserved strictly for dense ≥ 64×64 blocks.
3. **Impact-Driven Deformable Terrain (One Spatial Truth):**
   - Chunked `64×64`-tile mutable `HeightFieldGrid` with volume-conserving impact cratering, displaced rim ejecta, talus angle-of-repose relaxation, incremental tile quadtree refit, and optional sparse `8³`-brick volumetric `SdfVolume` tunnels/overhangs.
   - Native Metal 4 global thermal erosion & multi-crater shockwave batches (`1024×1024`).
4. **Full 2-Way Air & Water Fluid Dynamics:**
   - Dual-tier **Water**: ultra-low-power 2.5D shallow-water wave heightfield + Metal 4 FP16 3D incompressible Eulerian solver (`64³`–`128×64×128`), exact Archimedes buoyancy & center-of-buoyancy righting torque, quadratic drag, and 2-way bow-wave momentum coupling.
   - 3D Stratified **Air**: spherical planetary or flat exponential atmosphere ($\rho(h) \to 0$ vacuum in orbit), airfoil lift/stall/induced drag/weathervane torque, and Metal 4 FP16 3D wind/vorticity wake advection.
5. **Full Rigid, Constraint, Soft Matter & Actor Suite:**
   - All convex primitives, QuickHull, active-edge `TriangleMesh` (`u64 SubShapeId`), `Compound`, GJK/EPA + 4-point manifold clipping, 64-shard `ManifoldCache`, opt-in parallel `SweptCcd`.
   - Warm-started PGS/TGS `ContactSolver`, `LargeIslandSplitter`, all 12 joint types (`Fixed`, `Point`, `Distance`, `Hinge`, `Slider`, `Cone`, `SwingTwist`, `SixDof`, `Gear`, `RackAndPinion`, `Pulley`, `Path`), compact SoA XPBD soft bodies & Cosserat-rod hair, parallel `CharacterVirtual`, unified Wheeled/Tracked/Motorcycle `VehicleController`, and `RagdollRig`.

---

## Ontological Architecture & Enforced Guardrails

Boil enforces a strict **7-layer acyclic DAG** with **zero inverse dependencies**, **zero L5A/L5B sibling cross-dependencies**, **hermetic public headers**, and a hard **`≤ 1,000 LOC` cap per file** checked automatically on every build via [check_architecture.py](tools/check_architecture.py):

```text
L7_api        (boil::World C++20 Facade, boil_* C11 ABI, SwiftPM Wrapper)
  └─ L6_world      (WorldCore, StepPipeline, PersistentIslands, RelativeFrameProjector)
       ├─ L5_actors     (character | vehicle | ragdoll — disjoint siblings)
       └─ L5_domains    (rigid | soft | terrain | fluid — disjoint siblings, coupled via L3 exchange buffers)
            └─ L4_spatial    (SpaceBroadphase TLAS/BLAS, ManifoldCache, Narrowphase, SweptCcd, QueryEngine)
                 └─ L3_matter     (SpacePos, ReferenceFrameTree, GravityField, SoA BodyStore, MaterialTable)
                      └─ L2_geometry   (Primitives, GJK/EPA, BVH4, ConvexHull, TriangleMesh, HeightField, SDF)
                           └─ L1_substrate  (NEON/DQuat/SME2 Math, QoS JobScheduler, ThermalGovernor, Metal 4)
                                └─ L0_core       (Handles, Result, Units, FrameArena, AlignedBuffer, SlotMap, Telemetry)
```

---

## Building, Testing & Packaging

```bash
# Configure & build (macOS Apple Silicon)
cmake -B .build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBOIL_TARGET_CPU=apple-m5
cmake --build .build/release -j

# Run all 159 unit/E2E/C-ABI tests + strict architecture linter
ctest --test-dir .build/release --output-on-failure
python3 tools/check_architecture.py --strict-no-legacy

# Run C++20 & pure C11 examples
./.build/release/hello_boil
./.build/release/hello_boil_c

# Run head-to-head, cruel stress & Metal 4 scaled-up benchmarks
./.build/release/boil_bench --scene=all --metallib=.build/release/boil.metallib
./.build/release/boil_cruel_stress --scene=all --metallib=.build/release/boil.metallib

# Launch the interactive Blood 0.0.28 native macOS showcase app (or --headless)
./examples/blood_showcase/run.sh
./examples/blood_showcase/run.sh --headless

# Build standalone universal Apple Silicon XCFramework (macOS + iOS + iOS Simulator) & verify SwiftPM
./tools/build_xcframework.sh --ios
swift build
```

See [benchmarks/boil_vs_jolt_report.md](benchmarks/boil_vs_jolt_report.md) for measured Apple M5 Max head-to-head & cruel stress results, and [benchmarks/power_battery_report.md](benchmarks/power_battery_report.md) for macOS & iOS Nominal vs. Maxxed-Out power & battery estimations.

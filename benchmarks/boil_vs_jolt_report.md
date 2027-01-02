# Boil vs. Vanilla C++ JoltPhysics — Apple M5 Max Benchmark, Cruel Stress & Architecture Report

- **Hardware:** Apple M5 Max (18 CPU cores: 6 Super + 12 Performance, 40 GPU cores, Metal 4, 48 GiB UMA, SME2 `svl=64 B`)
- **Compiler:** Apple Clang 21.0.0 (`arm64-apple-darwin27.3.0`), Release `-O3 -flto=thin -mcpu=apple-m5`
- **Benchmark Snapshot Baseline:** Measured on `perf/optimize-slow-tests` (`2a1a5641` + P5 craft spawn-lane cleanup) — **not** re-run in PR #8. Section 1 verification counts below are refreshed to the current repository state (`2027-01-02`, post-PR #7); Sections 2–6 preserve the uncontested M5 Max benchmark snapshot.
- **Conditions:** Clean, uncontested idle runs (`Thermal: Nominal`, `uptime` load `4.90 / 2.30 / 1.87`), measured back-to-back against prebuilt Vanilla JoltPhysics `Distribution` (`dist_f64` & `dist_f32`) binaries on the same Apple M5 Max after all Wave 1–3b optimizations and double-audit hardening (thin-wall compound containment, unique mesh keys, ARM64 `WFE`/`SEV` scheduler, NaN-safe SIMD, 17-shape collision matrix, continuous 2-body CCD, 2-point capsule manifold, symmetric GPU rigid momentum, and deferred multi-domain Metal 4 batching).
- **Power & Battery Estimations:** See [power_battery_report.md](power_battery_report.md) for macOS & iOS `Nominal` vs. `Maxxed-Out` wattage & battery drain estimates.

---

## 1. Architectural Quality & Verification Gates

| Metric | Verified Result |
| :--- | :--- |
| Total Boil source/header/shader files scanned (`check_architecture.py --strict-no-legacy --fail-on-warnings`) | **221 / 221 files** (`include/boil/`, `src/`, `shaders/`) |
| Files exceeding 1,000 LOC hard cap / warnings `> 800` LOC | **0 violations / 0 warnings** (221/221 `<= 800` LOC) |
| Upward layer dependencies / include cycles / sibling & `L5_actors ↔ L5_domains` violations | **0** |
| Public header internal/platform leaks (`<arm_neon.h>`, Metal, ObjC) | **0** |
| Legacy non-Apple platform tokens / `Jolt/` directory | **0** (100% retired) |
| Invariant check (`tools/check_invariants.py --suite all`) | **5 / 5 suites PASSED** (107 sources, 6 shaders, 39 tests; **254/254** C11 ABI v2 ↔ Swift bindings, 180 Blood FFI; determinism, no-exc/rtti, `BodyStore` SoA `<=47`, 31 Metal kernels, 36 Metal4-only Swift files, 257 SPDX headers; 11 proof suites, 3 harnesses, 19-scene Blood inventory; 8 Swift exemplars, 7 skill references, 5 recipes, 66 markdown links) |
| CTest (baseline snapshot at `2a1a5641`+; current build dir is `.build/cmake-release`) | **2 / 2 PASSED** (`boil_unit_tests` `1.64 s`, `boil_arch_lint` `0.13 s`, total `1.77 s`) |
| Automated C++ unit, 17-shape collision matrix, audit-regression & C11 ABI v2 tests (baseline snapshot `boil_tests`) | **265 / 265 test cases, 1,246,032 assertions PASSED** (`0 failed, 0 skipped`) |
| Standalone Blood `0.0.28` Showcase App (`examples/blood_showcase/`, baseline snapshot) | `blood check` OK, **`36 / 36` Blood tests PASSED** (`BLOOD_NO_VERDICT_CACHE=1`), incl. `2,909,600`-tri (`2,556,800` terrain + `352,800` wrecks) & `2,505,252`-tri Mega-Wayfarer 2× Driftfall mega-mesh tests |
| Standalone Packaging (`./tools/build_xcframework.sh --ios`, portable `apple-m1` default) | `dist/Boil.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator`, **`254 / 254`** C11 ABI v2 `boil_*` symbols exported across all 3 slices, **254/254** Swift bindings, `missing=0, extra=0`) |

---

## 2. Back-to-Back Head-to-Head vs. Vanilla C++ JoltPhysics (`boil_bench` vs. `PerformanceTest`, 200 steps @ 60 Hz, 18 cores, Idle M5 Max)

| Scene | Boil `498d5fa5` Baseline | Boil Audited (`2a1a5641`+) | Vanilla Jolt `dist_f64` (`LinearCast`) | Vanilla Jolt `dist_f32` (`LinearCast`) | Speedup vs. Jolt (`f64` / `f32`) | Gain vs. `498d5fa5` |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **`Pyramid`** (1,240 boxes, `12v/3p` unnerfed) | `1.101 ms` (`908.5 Hz`) | **`0.687 ms`** (`1,455.1 Hz`)* | `2.030 ms` (`492.6 Hz`) | `2.111 ms` (`473.8 Hz`) | **2.95× faster** (`3.07×` vs `f32`) | **1.60×** |
| **`ConvexVsMesh`** (1,764 mixed vs 20k tris, `12v/3p` vs Jolt `4v/1p`) | `0.804 ms` (`1,243.3 Hz`) | **`0.207 ms`** (`4,825.2 Hz`)* | `0.379 ms` (`2,635.3 Hz`) | `0.375 ms` (`2,663.5 Hz`) | **1.83× faster** (`1.81×` vs `f32`) | **3.88×** |
| **`HighSpeed`** (5,000 `LinearCast` @ 250 m/s, `out50=0`†) | `1.966 ms` (`508.6 Hz`) | **`0.612 ms`** (`1,634.0 Hz`)* | `1.338 ms` (`747.4 Hz`) | `1.346 ms` (`742.7 Hz`) | **2.19× faster** (`2.20×` vs `f32`) | **3.21×** |
| **`CharacterVirtual`** (100 chars + 100 boxes + 20k tris) | `0.675 ms` (`1,481.6 Hz`) | **`0.337 ms`** (`2,968.5 Hz`)* | `0.917 ms` (`1,091.0 Hz`) | `0.908 ms` (`1,101.6 Hz`) | **2.72× faster** (`2.69×` vs `f32`) | **2.00×** |
| **`SpaceOrbital1000`** (1,000 bodies @ `10¹⁵ m`, 10 km/s) | `0.145 ms` (`6,914.2 Hz`) | **`0.116 ms`** (`8,637.6 Hz`)* | *Unsupported* | *Unsupported* | **Boil-exclusive (`0.000e+00 m` drift)** | **1.25×** |

*\*3-run consecutive idle repeatability (`--scene=...`): `Pyramid` `0.685 / 0.687 / 0.691 ms`; `HighSpeed` `0.623 / 0.629 / 0.627 ms`; `ConvexVsMesh` `0.198 / 0.200 / 0.200 ms`; `CharacterVirtual` `0.336 / 0.338 / 0.345 ms`; `SpaceOrbital1000` `0.107 / 0.112 / 0.112 ms`.*
*†`HighSpeed` containment verified with zero escapes (`out50=0`) on both `convex_radius=0.02f` (`0.629 ms`, `1,590.1 Hz`) and `convex_radius=0.00f` (`0.635 ms`, `1,573.9 Hz`).*
*Reference Vanilla Jolt `Discrete` (`-i=200 -t=18`): `Pyramid` `462.4 Hz` (`f64`) / `439.9 Hz` (`f32`) → Boil **3.15× / 3.31×**; `ConvexVsMesh` `2,759.9 / 2,773.2 Hz` → **1.75× / 1.74×**; `HighSpeed` `740.0 / 743.9 Hz` → **2.21× / 2.20×**; `CharacterVirtual` `1,087.1 / 1,109.9 Hz` → **2.73× / 2.67×**.*
*Overall Jolt-matched sweep: **1.83×–2.95× faster than Vanilla Jolt `dist_f64` `LinearCast`** (**1.81×–3.07×** vs `dist_f32` `LinearCast`, **1.75×–3.15×** vs `dist_f64` `Discrete`, **1.74×–3.31×** vs `dist_f32` `Discrete`) while running full `SpacePos`/`DQuat`/`f64` velocity and `12v/3p` unnerfed solver iterations.*

---

## 3. Cross-Apple-Silicon Dynamic Core Scaling & Bit-Exact Determinism (200 steps @ 60 Hz)

Measured via `boil::World` (`WorldDesc::worker_threads = 1, 6, 8, 0`) on the idle M5 Max. Zero hardcoded core counts are used in the engine; `JobScheduler` auto-probes `hw.perflevel*` topology at runtime, and hot working sets stay sized to `64 KB` L1D (`32 B` `HotVelBody`, `8 KB` radix/SwissTable `ctrl`, `<= 16 KB` CCD bucket histogram, `<= 32 KB` BVH4/merge write heads).

| Topology Profile (`worker_threads`) | `Pyramid` `avg_ms` | `Pyramid` `steps/s` | `Pyramid` State Hash (FNV-1a) | `HighSpeed` (`cr=0.02`) `avg_ms` | `HighSpeed` `steps/s` | `out50` | `HighSpeed` State Hash (FNV-1a) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| **`1T`** (`worker_threads=1`) | `1.894 ms` | `528.1` | `0xf020ab301b09954d` | `3.349 ms` | `298.6` | `0` | `0x27bddb10a0998293` |
| **`6T`** (iPhone `2P+4E` core-count eq.) | **`0.678 ms`** | **`1,475.4`** | `0xf020ab301b09954d` | **`0.850 ms`** | **`1,176.4`** | `0` | `0x27bddb10a0998293` |
| **`8T`** (iPad / Air `4P+4E` core-count eq.) | **`0.704 ms`** | **`1,420.2`** | `0xf020ab301b09954d` | **`0.802 ms`** | **`1,247.0`** | `0` | `0x27bddb10a0998293` |
| **`auto`** (M5 Max `6P+12E`, `worker_threads=0`) | **`0.672 ms`** | **`1,489.0`** | `0xf020ab301b09954d` | **`0.629 ms`** | **`1,590.1`** | `0` | `0x27bddb10a0998293` |

- **Sub-1 ms on both `Pyramid` and `HighSpeed` even at `6T` (`2P+4E` core-count equivalent)** (`0.678 ms` and `0.850 ms`), and `1T` `Pyramid` (`1.894 ms`) even beats 18-core Vanilla Jolt `dist_f64` (`2.030 ms`).
- **Bit-exact determinism:** identical 64-bit FNV-1a pose/quaternion/velocity bit hashes across all 4 thread configurations for both `Pyramid` (`0xf020ab301b09954d`) and `HighSpeed` (`0x27bddb10a0998293`).
- *(Note: `worker_threads > 0` configures `perf_workers = worker_threads - 1, eff_workers = 0` on the host M5 Max; actual iPhone/iPad SoC clock and E-core ratios will differ slightly from host Super-core scaling.)*

---

## 4. Cruel Stress Test — Original Baseline vs. Audited Hardened Boil (`boil_cruel_stress`, 9/9 PASS)

| Scene | Scale | Original `master` Baseline | Audited Hardened Boil | `p95_ms` | Speedup | Status / Correctness |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C1_Hypervelocity5k`** | 5,000 `LinearCast` @ 250–1,500 m/s | `27.059 ms` (FAIL: `escaped=39`) | **`1.126 ms`** (`887.8 Hz`) | `2.935 ms` | **24.03×** | **PASS (`nans=0, escaped=0, c=418`)** |
| **`C2_MegaPileBowl6k`** | 6,000 mixed shapes vs 20k-tri bowl | `17.632 ms` (`p95=41.15`, FAIL: `fell=12`) | **`1.742 ms`** (`574.2 Hz`) | `5.113 ms` | **10.12×** (8.05× p95) | **PASS (`c=10908, isl=4605, fell=0`)** |
| **`C3_DeepTower20`** | 2,870 boxes (20-layer pyramid, 10,280 contacts) | `13.253 ms` (`p95=22.47`) | **`2.835 ms`** (`352.8 Hz`) | `3.677 ms` | **4.67×** (6.11× p95) | **PASS (`c=10280, isl=25, top_y=19.51m`)** |
| **`C4_ArticBombard`** | 60×12-bone rigs (660 joints) + 120 crater asteroids | `0.661 ms` | **`0.738 ms`** (`1,354.6 Hz`) | `1.268 ms` | `0.90×` (2-pt capsules + interleaved pos) | **PASS (`c=981, joints=660, trev=532`)** |
| **`C5_MultiPhysicsAll`** | 1M water + 262k air + 400 floaters + 16k cloth + 100 chars + 500 orbital @ `10¹⁵ m` | `53.434 ms` (FAIL: `orb_drift=2.00 m`) | **`2.276 ms`** (`439.3 Hz`, deferred Metal 4) | `2.978 ms` | **23.48×** | **PASS (`orb_drift=0.00e+00 m, isl=626`)** |
| **`C6_Metal4Rigid250k`** | 250,000 colliding GPU bodies (symmetric momentum) | `5.122 ms` | **`1.178 ms`** (`848.6 Hz`, `gpu=0.97`) | `1.578 ms` | **4.35×** | **PASS (exact Newton 3rd law)** |
| **`C6_Metal4Rigid500k`** | 500,000 colliding GPU bodies (symmetric momentum) | `17.433 ms` | **`2.256 ms`** (`443.2 Hz`, `gpu=2.03`) | `2.748 ms` | **7.73×** | **PASS (exact Newton 3rd law)** |
| **`C6_Metal4Cloth262k`** | 262,144 verts / 1,045,506 edges XPBD | `1.042 ms` | **`0.971 ms`** (`1,030.2 Hz`, `gpu=0.76`) | `1.029 ms` | **1.07×** | **PASS (`edges=1045506`)** |
| **`C6_Metal4Terrain4M`** | 4,194,304 cells (`2048²`), 200 craters + 6 erodes | `10.275 ms` (`gpu=2.99`) | **`1.495 ms`** (`669.1 Hz`, `gpu=0.46`) | `1.600 ms` | **6.87×** (6.50× GPU) | **PASS (`200c+6e`)** |
| **Suite Total (9 Scenes)** | **All cruel scenes combined** | **`145.91 ms`** (`6/9` PASS) | **`14.62 ms`** (**`9/9` PASS**) | — | **9.98× composite (up to 24.0×)** | **0 escapes, 0 fall-throughs, 0.00 m drift** |

---

## 5. 2× Representative Driftfall World & Hybrid Craft Suite (`boil_driftfall_2x`, 120 Hz, `p95 <= 4.0 ms`, 5/5 PASS)

Post-fix: the 16 articulated craft rows in `P5_Fleet32_Soak600` spawn cleanly on the headland flanks (`cz ∈ {-104, -80, +80, +104}`) strictly outside the central hypervelocity diver aim lane `z ∈ (-68, +68)`, matching the static boulder exclusion zone.

| Pillar | Ticks | `avg_ms` | `p50_ms` | `p95_ms` | `max_ms` | Phases (`bp/np/slv/sft/fl/tr` µs) | Integrity | Status | Detail |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| **`P1_PlanetCoastal2x`** | `120` | **`0.010`** | `0.006` | **`0.018`** | `0.114` | `0 / 1 / 1 / 0 / 6 / 0` | `nan=0 tun=0` | **PASS** | `cr=17.47m pad=0.0 soil=0.0044m3 ck=OK rest_d=0.0e+00` |
| **`P2_Hybrid76Chute1536`** | `240` | **`0.615`** | `0.636` | **`0.898`** | `0.936` | `2 / 45 / 16 / 541 / 2 / 0` | `nan=0 tun=0` | **PASS** | `ch=1536 v=16.7/26.7 cy=41.1 dP=0e+00 dL=0e+00 sp=0.0deg` |
| **`P3_Rover54w12_Eva2x`** | `240` | **`0.029`** | `0.023` | **`0.106`** | `0.138` | `0 / 0 / 1 / 6 / 0 / 0` | `nan=0 tun=0` | **PASS** | `z=2.09m ack=1 e1=-7.0 e2d=3.7 trev+137` |
| **`P4_Skylark44Aero`** | `480` | **`0.002`** | `0.002` | **`0.002`** | `0.009` | `0 / 0 / 0 / 0 / 0 / 0` | `nan=0 tun=0` | **PASS** | `L/D=15.06 (18 avg) p=[3.6,5.0]` |
| **`P5_Fleet32_Soak600`** | `600` | **`0.261`** | `0.245` | **`0.380`** | `0.475` | `28 / 75 / 62 / 0 / 12 / 3` | `nan=0 tun=0 off=0` | **PASS** | `gpu=1/1 imp=16/16 trev+225 ej=176 wave=0.194m dyn=528/528(slp=0)` |

- **`P5_Fleet32_Soak600` Budget Check:** `p95 = 0.380 ms` vs. Driftfall `4.000 ms` target (**10.5× headroom**; `dyn_active=528, dyn_sleeping=0, static=513, total=1041`, `off=0, nan=0, tun=0`).

---

## 6. Scaled-Up Apple Silicon Metal 4 GPU Stress Suite (`boil_bench`, 7/7 PASS)

| Scene | Scale | Wall `avg_ms` | `p95_ms` | GPU `avg_ms` | Throughput | Status / Detail |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Metal4Rigid50k`** | 50,000 colliding rigid bodies (symmetric momentum) | **`0.911 ms`** | `1.182 ms` | `0.694 ms` | **`1,097.6 steps/s`** | **PASS** (`jacobi=4 sub=1`) |
| **`Metal4Rigid100k`** | 100,000 colliding rigid bodies (symmetric momentum) | **`0.838 ms`** | `1.350 ms` | `0.640 ms` | **`1,193.7 steps/s`** | **PASS** (`jacobi=4 sub=1`) |
| **`Metal4Cloth65k`** | 65,536 verts / 260,610 edges XPBD | **`0.393 ms`** | `0.443 ms` | `0.211 ms` | **`2,541.7 steps/s`** | **PASS** (`260610 edges`) |
| **`Metal4Hair65k`** | 65,536 verts (`4,096 × 16` strands, lazy readback) | **`0.258 ms`** | `0.284 ms` | `0.096 ms` | **`3,869.3 steps/s`** | **PASS** (`4096x16 strands`) |
| **`Metal4Terrain1M`** | 1,048,576 cells (`1024²`), 100 craters + 6 erodes | **`1.085 ms`** | `1.492 ms` | `0.124 ms` | **`921.6 steps/s`** | **PASS** (`100c+6erode tiles=171`) |
| **`Metal4Water1M`** | 1,048,576 FP16 3D voxels (`128×64×128`), 11 passes | **`0.544 ms`** | `0.591 ms` | `0.367 ms` | **`1,838.4 steps/s`** | **PASS** (`passes=11 div=1.63e-04`) |
| **`Metal4Air262k`** | 262,144 FP16 3D voxels (`64³`) | **`0.188 ms`** | `0.225 ms` | `0.039 ms` | **`5,313.8 steps/s`** | **PASS** (`vmax=7.8 wmax=4.4`) |

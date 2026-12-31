# Boil vs. Vanilla C++ JoltPhysics — Apple M5 Max Benchmark, Cruel Stress & Architecture Report

- **Hardware:** Apple M5 Max (18 CPU cores: 6 Super + 12 Performance, 40 GPU cores, Metal 4, 48 GiB UMA, SME2 `svl=64 B`)
- **Compiler:** Apple Clang 21.0.0 (`arm64-apple-darwin27.3.0`), Release `-O3 -flto=thin -mcpu=apple-m5`
- **Conditions:** Clean, uncontested idle runs (`Thermal: Nominal`), measured back-to-back after all first-principles physics, 17-shape collision matrix, continuous 2-body CCD, 2-point capsule manifold, symmetric GPU rigid momentum, and deferred multi-domain Metal 4 batching fixes.
- **Power & Battery Estimations:** See [power_battery_report.md](power_battery_report.md) for macOS & iOS `Nominal` vs. `Maxxed-Out` wattage & battery drain estimates.

---

## 1. Architectural Quality Verification (`tools/check_architecture.py --strict-no-legacy`)

| Metric | Boil Result |
| :--- | :--- |
| Total Boil source/header/shader files scanned | **121 files** (`include/boil/`, `src/L0..L7`, `shaders/`) |
| Files exceeding 1,000 LOC hard cap | **0** (**0 warnings > 800 LOC**) |
| Upward layer dependencies / include cycles | **0** |
| Sibling & `L5_actors ↔ L5_domains` cross-dependencies | **0** (mechanically enforced bidirectionally) |
| Public header internal/platform leaks (`<arm_neon.h>`, Metal, ObjC) | **0** |
| Legacy non-Apple platform tokens / `Jolt/` directory | **0** (100% retired) |
| Automated unit, 17-shape collision matrix, E2E & C11 ABI v2 tests | **177 / 177 test cases (703,000+ assertions) PASSED** (`1.82 s`) |
| Standalone Blood `0.0.28` Showcase App | `examples/blood_showcase/` (`blood build --release` OK, `13/13` Blood tests PASS, `--headless` `11/11` strict motion-quality proofs PASS) |
| Standalone Packaging | `dist/Boil.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator`, `84/84` ABI v2 symbols exported across all 3 slices) + `swift build` **PASS** |

---

## 2. Head-to-Head vs. Vanilla C++ JoltPhysics (`boil_bench` vs. `PerformanceTest`, 200 steps @ 60 Hz, 18 cores, Idle)

| Scene | Boil (full `SpacePos`/`DQuat`/`f64` vel + all fixes) | Vanilla Jolt `dist_f64` | Vanilla Jolt `dist_f32` | Ratio (vs. Jolt `f64` / `f32`) |
| :--- | ---: | ---: | ---: | :--- |
| **`Pyramid`** (1,240 dynamic boxes) | **908.5 steps/s** (`1.101 ms`) | 436.7 steps/s (`2.290 ms`) | 436.1 steps/s (`2.293 ms`) | **Boil 2.08× faster** (`2.08×` vs `f32`) |
| **`CharacterVirtual`** (100 chars + 100 boxes + 20k tris) | **1,481.6 steps/s** (`0.675 ms`) | 1,050.4 steps/s (`0.952 ms`) | 1,075.2 steps/s (`0.930 ms`) | **Boil 1.41× faster** (`1.38×` vs `f32`) |
| **`HighSpeed`** (5,000 `LinearCast` @ 250 m/s) | **508.6 steps/s** (`1.966 ms`) | 717.5 steps/s (`1.394 ms`) | 738.1 steps/s (`1.355 ms`) | `0.71×` (`0.69×` vs `f32`; Boil runs full 2-body CCD, 0 escapes) |
| **`ConvexVsMesh`** (1,764 mixed shapes vs 20k-tri mesh) | **1,243.3 steps/s** (`0.804 ms`, 10v/2p) | 2,814.6 steps/s (`0.355 ms`, 4v/1p) | 2,770.0 steps/s (`0.361 ms`, 4v/1p) | `0.44×` (`0.45×` vs `f32`; Boil runs 2.5× more solver iters) |
| **`SpaceOrbital1000`** (1,000 constrained bodies @ `10¹⁵ m`, 10 km/s) | **6,914.2 steps/s** (`0.145 ms`) | *Unsupported* | *Unsupported* | **Boil-exclusive (`0.000e+00 m` drift)** |

---

## 3. Cruel Stress Test — Original Baseline vs. Current Hardened Boil (`boil_cruel_stress`)

| Scene | Scale | Original `master` Baseline | Current Hardened Boil | Speedup | Status / Correctness |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`C1_Hypervelocity5k`** | 5,000 `LinearCast` @ 250–1,500 m/s | `27.059 ms` (FAIL: `escaped=39`) | **`2.171 ms`** (`460.6 Hz`) | **12.46×** | **PASS (`escaped=0, nans=0`, 2-body momentum)** |
| **`C2_MegaPileBowl6k`** | 6,000 mixed shapes vs 20k-tri bowl | `17.632 ms` (`p95=41.15`, FAIL: `fell=12`) | **`2.956 ms`** (`p95=6.75`, `338.3 Hz`) | **5.96×** (6.10× p95) | **PASS (`fell=0, c=9895`)** |
| **`C3_DeepTower20`** | 2,870 boxes (20-layer pyramid, 10,280 contacts) | `13.253 ms` (`p95=22.47`) | **`2.980 ms`** (`p95=3.35`, `335.5 Hz`) | **4.45×** (6.71× p95) | **PASS (`top_y=19.46 m`)** |
| **`C4_ArticBombard`** | 60×12-bone rigs (660 joints) + 120 crater asteroids | `0.661 ms` | **`0.953 ms`** (`1,049.5 Hz`) | `0.69×` (now w/ real 2-pt capsules + interleaved pos) | **PASS (`trev=401`)** |
| **`C5_MultiPhysicsAll`** | 1M water + 262k air + 400 floaters + 16k cloth + 100 chars + 500 orbital @ `10¹⁵ m` | `53.434 ms` (FAIL: `orb_drift=2.00 m`) | **`1.861 ms`** (`537.3 Hz`, deferred Metal 4!) | **28.71×** | **PASS (`orb_drift=0.00e+00 m`)** |
| **`C6_Metal4Rigid250k`** | 250,000 colliding GPU bodies (symmetric momentum) | `5.122 ms` | **`1.630 ms`** (`gpu=1.45`, `613.6 Hz`) | **3.14×** | **PASS (exact Newton 3rd law)** |
| **`C6_Metal4Rigid500k`** | 500,000 colliding GPU bodies (symmetric momentum) | `17.433 ms` | **`3.350 ms`** (`gpu=3.14`, `298.5 Hz`) | **5.20×** | **PASS (exact Newton 3rd law)** |
| **`C6_Metal4Cloth262k`** | 262,144 verts / 1,045,506 edges XPBD | `1.042 ms` | **`0.980 ms`** (`gpu=0.76`, `1,020.1 Hz`) | **1.06×** | **PASS** |
| **`C6_Metal4Terrain4M`** | 4,194,304 cells (`2048²`), 200 craters + 6 erodes | `10.275 ms` (`gpu=2.99`) | **`1.496 ms`** (`gpu=0.46`, `668.7 Hz`) | **6.87×** (6.50× GPU) | **PASS (atomic dirty flags)** |
| **Suite Total (9 Scenes)** | **All cruel scenes combined** | **`145.91 ms`** (`6/9` PASS) | **`18.38 ms`** (**`9/9` PASS**) | **7.94× composite (up to 28.7×)** | **0 escapes, 0 fall-throughs, 0.00 m drift** |

---

## 4. Scaled-Up Apple Silicon Metal 4 GPU Stress Suite (`boil_bench`)

| Scene | Scale | Boil Wall avg_ms | Boil GPU ms | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| **`Metal4Rigid50k`** | 50,000 colliding rigid bodies (symmetric momentum) | **0.788 ms** | 0.595 ms | **1,269.8 steps/s** |
| **`Metal4Rigid100k`** | 100,000 colliding rigid bodies (symmetric momentum) | **0.965 ms** | 0.778 ms | **1,036.2 steps/s** |
| **`Metal4Cloth65k`** | 65,536 verts / 260,610 edges XPBD | **0.366 ms** | 0.210 ms | **2,734.4 steps/s** |
| **`Metal4Hair65k`** | 65,536 verts (`4,096 × 16` strands, lazy readback) | **0.232 ms** | 0.096 ms | **4,316.7 steps/s** |
| **`Metal4Terrain1M`** | 1,048,576 cells (`1024²`), 100 craters + 6 erodes | **0.913 ms** | 0.122 ms | **1,095.1 steps/s** |
| **`Metal4Water1M`** | 1,048,576 FP16 3D voxels (`128×64×128`), 11 passes | **0.528 ms** | 0.368 ms | **1,892.4 steps/s** |
| **`Metal4Air262k`** | 262,144 FP16 3D voxels (`64³`) | **0.143 ms** | 0.013 ms | **6,983.2 steps/s** |

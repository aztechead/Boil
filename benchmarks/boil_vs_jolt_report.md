# Boil vs. Vanilla C++ JoltPhysics — Apple M5 Max Benchmark, Cruel Stress & Architecture Report

- **Hardware:** Apple M5 Max (18 CPU cores: 6 Super + 12 Performance, 40 GPU cores, Metal 4, 48 GiB UMA, SME2 `svl=64 B`)
- **Compiler:** Apple Clang 21.0.0 (`arm64-apple-darwin27.3.0`), Release `-O3 -flto=thin -mcpu=apple-m5`
- **Power & Battery Estimations:** See [power_battery_report.md](power_battery_report.md) for macOS & iOS `Nominal` vs. `Maxxed-Out` wattage & battery drain estimates.

---

## 1. Architectural Quality Verification (`tools/check_architecture.py --strict-no-legacy`)

| Metric | Boil Result |
| :--- | :--- |
| Total Boil source/header/shader files scanned | **114 files** (`include/boil/`, `src/L0..L7`, `shaders/`) |
| Files exceeding 1,000 LOC hard cap | **0** (**0 warnings > 800 LOC**) |
| Upward layer dependencies / include cycles | **0** |
| Sibling cross-domain dependencies (`L5_domains` / `L5_actors`) | **0** |
| Public header internal/platform leaks (`<arm_neon.h>`, Metal, ObjC) | **0** |
| Legacy non-Apple platform tokens / `Jolt/` directory | **0** (100% retired) |
| Automated unit, E2E & C11 ABI tests | **159 / 159 test cases, 672,786 / 672,786 assertions PASSED** (`0.75 s`) |
| Standalone Blood `0.0.28` Showcase App | `examples/blood_showcase/` (`blood check` OK, `5/5` Blood tests PASS, `--headless` 4/4 scenes PASS) |
| Standalone Packaging | `dist/Boil.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator` + `boil.metallib`) + `swift build` **PASS** |

---

## 2. Cruel Stress Test — Before vs. After Optimization (`boil_cruel_stress`)

| Scene | Scale | Original `master` Baseline | Optimized Boil (`perf/cruel-stress-10x`) | Speedup | Status / Correctness |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`C1_Hypervelocity5k`** | 5,000 `LinearCast` @ 250–1,500 m/s | `27.059 ms` (FAIL: `escaped=39`) | **`1.915 ms`** (`522.2 Hz`) | **14.13×** | **PASS (`escaped=0, nans=0`)** |
| **`C2_MegaPileBowl6k`** | 6,000 mixed shapes vs 20k-tri bowl | `17.632 ms` (`p95=41.15`, FAIL: `fell=12`) | **`3.081 ms`** (`p95=7.05`, `324.6 Hz`) | **5.72×** (5.83× p95) | **PASS (`fell=0, c=10007`)** |
| **`C3_DeepTower20`** | 2,870 boxes (20-layer pyramid, 10,280 contacts) | `13.253 ms` (`p95=22.47`) | **`3.211 ms`** (`p95=3.45`, `311.5 Hz`) | **4.13×** (6.51× p95) | **PASS (`top_y=19.46 m`)** |
| **`C4_ArticBombard`** | 60×12-bone rigs (660 joints) + 120 crater asteroids | `0.661 ms` | **`0.484 ms`** (`2,068 Hz`) | **1.37×** | **PASS (`trev=426`)** |
| **`C5_MultiPhysicsAll`** | 1M water + 262k air + 400 floaters + 16k cloth + 100 chars + 500 orbital @ `10¹⁵ m` | `53.434 ms` (FAIL: `orb_drift=2.00 m`) | **`3.638 ms`** (`274.9 Hz`) | **14.69×** | **PASS (`orb_drift=0.00e+00 m`)** |
| **`C6_Metal4Rigid250k`** | 250,000 colliding GPU bodies | `5.122 ms` | **`1.769 ms`** (`gpu=1.61`, `565.3 Hz`) | **2.90×** | **PASS** |
| **`C6_Metal4Rigid500k`** | 500,000 colliding GPU bodies | `17.433 ms` | **`2.999 ms`** (`gpu=2.84`, `333.5 Hz`) | **5.81×** | **PASS** |
| **`C6_Metal4Cloth262k`** | 262,144 verts / 1,045,506 edges XPBD | `1.042 ms` | **`0.945 ms`** (`gpu=0.78`, `1,058 Hz`) | **1.10×** | **PASS** |
| **`C6_Metal4Terrain4M`** | 4,194,304 cells (`2048²`), 200 craters + 6 erodes | `10.275 ms` (`gpu=2.99`) | **`1.533 ms`** (`gpu=0.46`, `652.4 Hz`) | **6.70×** (6.50× GPU) | **PASS** |
| **Suite Total (9 Scenes)** | **All cruel scenes combined** | **`145.91 ms`** (`6/9` PASS) | **`19.58 ms`** (**`9/9` PASS**) | **7.45× composite (up to 14.7×)** | **0 escapes, 0 fall-throughs, 0.00 m drift** |

---

## 3. Head-to-Head vs. Vanilla C++ JoltPhysics (`boil_bench`, 200 steps @ 60 Hz, 18 cores)

| Scene | Boil (full `SpacePos`/`DQuat`/`f64` vel) | Vanilla Jolt `dist_f64` | Vanilla Jolt `dist_f32` | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| **`Pyramid`** (1,240 dynamic boxes) | **884.9 steps/s** (`1.130 ms`) | 242.0 steps/s (`4.132 ms`) | 291.1 steps/s (`3.435 ms`) | **Boil 3.66× faster than Jolt `f64` (3.04× vs `f32`)** |
| **`CharacterVirtual`** (100 chars + 100 boxes + 20k tris) | **1,459.7 steps/s** (`0.685 ms`) | 853.7 steps/s (`1.171 ms`) | 895.4 steps/s (`1.117 ms`) | **Boil 1.71× faster than Jolt `f64` (1.63× vs `f32`)** |
| **`HighSpeed`** (5,000 `LinearCast` @ 250 m/s) | **581.0 steps/s** (`1.721 ms`) | 573.1 steps/s (`1.745 ms`) | 573.3 steps/s (`1.744 ms`) | **Boil beats Jolt `f64` & `f32` (32.9× faster than initial!)** |
| **`ConvexVsMesh`** (1,764 bodies vs 20k-tri mesh) | **1,231.4 steps/s** (`0.812 ms`, 8v/2p) | 2,108.9 steps/s (`0.474 ms`, 4v/1p) | 2,771.4 steps/s (`0.361 ms`, 4v/1p) | Boil runs 2× default solver iters (8v/2p vs Jolt's 4v/1p override) |
| **`SpaceOrbital1000`** (1,000 constrained bodies @ `10¹⁵ m`, 10 km/s) | **5,434.0 steps/s** (`0.184 ms`) | *Unsupported* | *Unsupported* | **`0.000e+00 m` drift** |

---

## 4. Scaled-Up Apple Silicon Metal 4 GPU Stress Suite (`boil_bench`)

| Scene | Scale | Boil Wall avg_ms | Boil GPU ms | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| **`Metal4Rigid50k`** | 50,000 colliding rigid bodies | **0.819 ms** | 0.607 ms | **1,220.7 steps/s** |
| **`Metal4Rigid100k`** | 100,000 colliding rigid bodies | **0.765 ms** | 0.608 ms | **1,307.4 steps/s** |
| **`Metal4Cloth65k`** | 65,536 verts / 260,610 edges XPBD | **0.362 ms** | 0.210 ms | **2,760.9 steps/s** |
| **`Metal4Hair65k`** | 65,536 verts (`4,096 × 16` strands) | **0.261 ms** | 0.102 ms | **3,825.7 steps/s** |
| **`Metal4Terrain1M`** | 1,048,576 cells (`1024²`), 100 craters + 6 erodes | **0.941 ms** | 0.122 ms | **1,063.0 steps/s** |
| **`Metal4Water1M`** | 1,048,576 FP16 3D voxels (`128×64×128`), 11 passes | **0.514 ms** | 0.370 ms | **1,945.3 steps/s** |
| **`Metal4Air262k`** | 262,144 FP16 3D voxels (`64³`) | **0.153 ms** | 0.013 ms | **6,536.7 steps/s** |

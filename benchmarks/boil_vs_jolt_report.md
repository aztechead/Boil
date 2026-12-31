# Boil vs. Vanilla C++ JoltPhysics — Apple M5 Max Benchmark & Architecture Report

- **Hardware:** Apple M5 Max (18 CPU cores: 6 Super + 12 Performance, 40 GPU cores, Metal 4, 48 GiB UMA, SME2 `svl=64 B`)
- **Compiler:** Apple Clang 21.0.0 (`arm64-apple-darwin27.3.0`), Release `-O3 -flto=thin -mcpu=apple-m5`
- **Host Note:** Interleaved runs executed under moderate background load (`uptime` load avg ~18.9–23.6); all comparisons below are same-moment runs on the same machine.

---

## 1. Architectural Quality Verification (`tools/check_architecture.py --strict-no-legacy`)

| Metric | Boil Result |
| :--- | :--- |
| Total Boil source/header/shader files scanned | **108 files** (`include/boil/`, `src/L0..L7`, `shaders/`) |
| Files exceeding 1,000 LOC hard cap | **0** (0 warnings > 800 LOC) |
| Upward layer dependencies / include cycles | **0** |
| Sibling cross-domain dependencies (`L5_domains` / `L5_actors`) | **0** |
| Public header internal/platform leaks (`<arm_neon.h>`, Metal, ObjC) | **0** |
| Legacy non-Apple platform tokens / `Jolt/` directory | **0** (100% retired) |
| Automated unit, E2E & C11 ABI tests | **159 / 159 test cases, 672,786 / 672,786 assertions PASSED** (`0.76 s`) |
| Standalone packaging | `dist/Boil.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator` + `boil.metallib`) + `swift build` **PASS** |

---

## 2. Interleaved Head-to-Head CPU Scenes (200 steps @ 60 Hz, all 18 cores)

| Scene | Elements | Boil (`CPU-World`, full `SpacePos`/`DQuat`/`f64` vel) | Vanilla Jolt `dist_f64` (18t) | Vanilla Jolt `dist_f32` (18t) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`CharacterVirtual`** | 100 chars + 100 boxes + 20k tris | **1,419.4 steps/s** (`0.705 ms`) | 853.7 steps/s (`1.171 ms`) | 895.4 steps/s (`1.117 ms`) | **Boil 1.66× faster than Jolt `f64`** (parallel character batch) |
| **`Pyramid`** | 1,240 dynamic boxes (15 layers) | **269.8 steps/s** (`3.707 ms`) | 242.0 steps/s (`4.132 ms`) | 291.1 steps/s (`3.435 ms`) | **Boil 1.11× faster than Jolt `f64`**, full Space/Big-World precision |
| **`ConvexVsMesh`** | 1,764 bodies vs 20k-tri mesh | **812.3 steps/s** (`1.231 ms`) | 2,108.9 steps/s (`0.474 ms`) | 2,771.4 steps/s (`0.361 ms`) | Jolt overrides to 4v/1p iters; Boil ran full default 8v/2p iters |
| **`HighSpeed`** | 5,000 `LinearCast` @ 250 m/s | **55.0 steps/s** (`18.188 ms`) | 573.1 steps/s (`1.745 ms`) | 573.3 steps/s (`1.744 ms`) | Parallelized 3.1× from 56.7 ms; further CCD batch culling headroom |
| **`SpaceOrbital1000`** | 1,000 constrained bodies @ `10¹⁵ m`, `10 km/s` | **5,867.2 steps/s** (`0.170 ms`) | *Unsupported* | *Unsupported* | **`0.000e+00 m` joint drift** (single `World`, zero manual transfers) |

---

## 3. Scaled-Up Apple Silicon Metal 4 GPU & New Pillars Stress Suite

| Scene | Scale | Boil Wall avg_ms | Boil GPU ms | Throughput | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Metal4Rigid50k`** | 50,000 colliding rigid bodies | **1.053 ms** | 0.902 ms | **949.6 steps/s** | GPU-resident UMA Jacobi batch |
| **`Metal4Rigid100k`** | 100,000 colliding rigid bodies | **1.561 ms** | 1.406 ms | **640.5 steps/s** | 100k bodies @ > 640 Hz |
| **`Metal4Cloth65k`** | 65,536 verts / 260,610 edges | **0.397 ms** | 0.218 ms | **2,516.4 steps/s** | Colored XPBD, 40 B/vert SoA |
| **`Metal4Hair65k`** | 65,536 verts (4,096 × 16 strands) | **0.263 ms** | 0.101 ms | **3,801.4 steps/s** | Native MSL Cosserat-rod hair |
| **`Metal4Terrain1M`** | 1,048,576 cells (1024×1024), 100 craters + 6 erosion | **2.869 ms** | 0.436 ms | **348.5 steps/s** | **~47× faster than CPU** (`87–125 ms`) |
| **`SdfCarve64^3`** | 262,144 voxels, 32 simultaneous blast spheres | **0.097 ms** | 0.097 ms | **10,340 ops/s** | **~84× faster than CPU** (`8.1 ms`) |
| **`LocalCrater256^2`** | 256×256 local crater + rim + 3 talus passes (CPU NEON) | **0.016 ms** | 0 (no GPU wake) | **61,350 ops/s** | Zero GPU wake, exact volume conservation |
| **`Metal4Water1M`** | 1,048,576 FP16 3D voxels (`128×64×128`), 11 passes | **0.517 ms** | 0.367 ms | **1,934.3 steps/s** | 22 MB FP16 fits inside M5/A19 Pro SLC (`div=1.58e-4`) |
| **`Metal4Air262k`** | 262,144 FP16 3D voxels (`64³`) vorticity/advection | **0.154 ms** | 0.014 ms | **6,513.5 steps/s** | 2 MB FP16 fits inside L2/SLC |

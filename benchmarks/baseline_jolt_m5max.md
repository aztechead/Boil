# Baseline C++ JoltPhysics Benchmark Results

> **WARNING — Contended CPU & Memory Environment:** During the `PerformanceTest` runs, `uptime` reported load averages **`54.93 / 59.85 / 44.69`** due to **33 concurrent `swift-frontend` compiler processes** (plus `Explorer` at ~108% CPU) running on this 18-core Apple M5 Max. Interleaved re-checks showed up to ~2× run-to-run variance on some scenes (e.g., `Pyramid LinearCast t=18` swung from 126/282 steps/s down to 62/60 steps/s, and `HighSpeed` / `CharacterVirtual` `dist_f32` vs `dist_f64` inverted between runs). Treat these timings as **rough contended-host baselines**; re-run the already-built binaries when the machine is idle for authoritative apples-to-apples comparisons.

## Environment & Toolchain

- **CPU:** Apple M5 Max, 18 logical CPUs (6 perflevel0 + 12 perflevel1)
- **Memory:** 48 GiB (51,539,607,552 bytes)
- **OS / Target:** `arm64-apple-darwin27.3.0`
- **Compiler:** Apple clang version 21.0.0 (`clang-2100.5.3.3`)
- **Build tools installed via Homebrew:** `cmake 4.5.2`, `ninja 1.13.2`
- **Repo state:** clean working tree (no git-tracked files modified; `git status --short` empty)
- **Build directory:** `/Users/meldn/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/41b60ae8-a6ac-45c7-bdff-612ac25e5b39/scratch/jolt_baseline_build`
- **CMake flags (both builds):** `-G Ninja -DCMAKE_BUILD_TYPE=Distribution -DTARGET_UNIT_TESTS=ON -DTARGET_PERFORMANCE_TEST=ON -DTARGET_HELLO_WORLD=ON -DTARGET_SAMPLES=OFF -DTARGET_VIEWER=OFF` plus `-DDOUBLE_PRECISION=OFF` (`dist_f32`) / `-DDOUBLE_PRECISION=ON` (`dist_f64`). Interprocedural optimizations (LTO) were ON automatically.
- **Shader / Metal note:** `JPH_USE_MTL` remained enabled (default), and compilation succeeded with zero warnings/errors, **but `dxc` and `Vulkan` SDK are not installed**, so `Jolt.metallib` could not be compiled. That causes the only 2 failures in `UnitTests`.

## Build Times

| Build | Configuration String | Configure | Build (18 cores) | User / Sys | Warnings/Errors |
|---|---|---:|---:|---:|---|
| `dist_f32` | `Single precision ARM 64-bit with instructions: NEON FMADD (16-bit ObjectLayer) (ObjectStream) (CPU Compute) (Metal)` | 2.9s | 45.106s | 162.55s / 14.83s | 0 / 0 |
| `dist_f64` | `Double precision ARM 64-bit with instructions: NEON FMADD (16-bit ObjectLayer) (ObjectStream) (CPU Compute) (Metal)` | 1.0s | 36.768s | 163.78s / 14.29s | 0 / 0 |

## UnitTests & HelloWorld

| Build | Test Cases | Assertions | Status | Wall Time |
|---|---:|---:|---|---:|
| `dist_f32` | 781 (779 passed, 2 failed, 0 skipped) | 1,043,552 (1,043,550 passed, 2 failed) | FAILURE (missing `Jolt.metallib` only) | 3.904s |
| `dist_f64` | 789 (787 passed, 2 failed, 0 skipped) | 1,054,570 (1,054,568 passed, 2 failed) | FAILURE (missing `Jolt.metallib` only) | 3.752s |

*(Exact 2 failed tests on both builds: `ComputeTests::TestComputeMTL` and `HairTests::TestHairGPU` — both fail solely because `Jolt.metallib` could not be opened due to missing `dxc`/`spirv-cross`.)*
*(Initial `UnitTests` invocation wall times before warm cache: `dist_f32` 4.007s, `dist_f64` 4.667s; assertion counts vary slightly across runs due to timing/non-deterministic internal iterations or randomized tests — first run had 1,044,149 / 1,054,991 assertions, same 2 Metal-shader failures.)*

| Binary | First/Cold Wall | Warm 5-run Min | Warm 5-run Median | Exit Code |
|---|---:|---:|---:|---:|
| `HelloWorld` (`dist_f32`) | 121.713 ms | 13.493 ms | 15.357 ms | 0 |
| `HelloWorld` (`dist_f64`) | 96.933 ms | 8.468 ms | 13.390 ms | 0 |

## PerformanceTest Matrix (500 steps/run, contended host)

| Scene | Quality | Threads | `dist_f32` steps/s | `dist_f32` ms/step | `dist_f32` wall | `dist_f32` hash | `dist_f64` steps/s | `dist_f64` ms/step | `dist_f64` wall | `dist_f64` hash |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `Ragdoll` | Discrete | 1 | 31.59 | 31.6559 | 16.11s | `0x8e06201687351feb` | 31.10 | 32.1520 | 16.36s | `0x7a5621d2e6ef5815` |
| `Ragdoll` | Discrete | 18 | 103.78 | 9.6354 | 4.99s | `0x8e06201687351feb` | 167.35 | 5.9754 | 3.06s | `0x7a5621d2e6ef5815` |
| `Ragdoll` | LinearCast | 1 | 21.90 | 45.6665 | 23.01s | `0x851c3d5163017654` | 18.52 | 53.9964 | 27.08s | `0x1d80ee58b12314c6` |
| `Ragdoll` | LinearCast | 18 | 105.41 | 9.4864 | 4.84s | `0x851c3d5163017654` | 117.02 | 8.5456 | 4.36s | `0x1d80ee58b12314c6` |
| `RagdollSinglePile` | Discrete | 1 | 16.21 | 61.6878 | 30.92s | `0x80e1f6e426e94843` | 10.12 | 98.7953 | 49.51s | `0x8e8cff226cc910d5` |
| `RagdollSinglePile` | Discrete | 18 | 99.41 | 10.0594 | 5.13s | `0x80e1f6e426e94843` | 53.41 | 18.7226 | 9.45s | `0x8e8cff226cc910d5` |
| `RagdollSinglePile` | LinearCast | 1 | 16.37 | 61.0902 | 30.65s | `0x562e8255c2159c35` | 7.11 | 140.5498 | 70.43s | `0xdb2d0f1d3ca0c4` |
| `RagdollSinglePile` | LinearCast | 18 | 95.71 | 10.4486 | 5.30s | `0x562e8255c2159c35` | 44.87 | 22.2870 | 11.24s | `0xdb2d0f1d3ca0c4` |
| `ConvexVsMesh` | Discrete | 1 | 148.33 | 6.7415 | 3.38s | `0x358f8811b524a843` | 90.72 | 11.0224 | 5.53s | `0xd9db394105fd470e` |
| `ConvexVsMesh` | Discrete | 18 | 410.19 | 2.4379 | 1.23s | `0x358f8811b524a843` | 502.78 | 1.9889 | 1.01s | `0xd9db394105fd470e` |
| `ConvexVsMesh` | LinearCast | 1 | 230.66 | 4.3353 | 2.18s | `0x63f705ee6069ca07` | 105.77 | 9.4544 | 4.74s | `0x4634aeab05c40ab6` |
| `ConvexVsMesh` | LinearCast | 18 | 820.56 | 1.2187 | 0.63s | `0x63f705ee6069ca07` | 534.89 | 1.8695 | 0.98s | `0x4634aeab05c40ab6` |
| `ConvexHullPile` | Discrete | 1 | 10.56 | 94.6894 | 47.37s | `0x63c2c366402a8935` | 7.55 | 132.4691 | 66.25s | `0x435f9dad5bc3ba60` |
| `ConvexHullPile` | Discrete | 18 | 62.06 | 16.1134 | 8.07s | `0x63c2c366402a8935` | 37.07 | 26.9790 | 13.51s | `0x435f9dad5bc3ba60` |
| `ConvexHullPile` | LinearCast | 1 | 16.60 | 60.2336 | 30.13s | `0x63c2c366402a8935` | 8.91 | 112.2444 | 56.14s | `0x435f9dad5bc3ba60` |
| `ConvexHullPile` | LinearCast | 18 | 56.45 | 17.7158 | 8.87s | `0x63c2c366402a8935` | 51.06 | 19.5832 | 9.81s | `0x435f9dad5bc3ba60` |
| `Pyramid` | Discrete | 1 | 84.17 | 11.8807 | 5.96s | `0x2788286563a4755` | 106.55 | 9.3854 | 4.70s | `0x437fe2250a9bc2a9` |
| `Pyramid` | Discrete | 18 | 119.31 | 8.3817 | 4.20s | `0x2788286563a4755` | 157.67 | 6.3423 | 3.18s | `0x437fe2250a9bc2a9` |
| `Pyramid` | LinearCast | 1 | 82.57 | 12.1109 | 6.07s | `0x2788286563a4755` | 133.55 | 7.4878 | 3.75s | `0x437fe2250a9bc2a9` |
| `Pyramid` | LinearCast | 18 | 126.49 | 7.9055 | 3.96s | `0x2788286563a4755` | 281.74 | 3.5493 | 1.78s | `0x437fe2250a9bc2a9` |
| `CharacterVirtual` | Discrete | 1 | 403.62 | 2.4776 | 1.25s | `0x5f8e9be25565c247` | 690.09 | 1.4491 | 0.74s | `0xaa05e946c6894c3a` |
| `CharacterVirtual` | Discrete | 18 | 427.64 | 2.3384 | 1.19s | `0x5f8e9be25565c247` | 595.38 | 1.6796 | 0.85s | `0xaa05e946c6894c3a` |
| `CharacterVirtual` | LinearCast | 1 | 323.08 | 3.0952 | 1.56s | `0xa50bf6b711597eb1` | 719.32 | 1.3902 | 0.71s | `0xb458deb5a12b80cb` |
| `CharacterVirtual` | LinearCast | 18 | 436.75 | 2.2897 | 1.16s | `0xa50bf6b711597eb1` | 633.44 | 1.5787 | 0.80s | `0xb458deb5a12b80cb` |
| `HighSpeed` | Discrete | 1 | 106.59 | 9.3822 | 4.71s | `0x158ee1beec677975` | 263.28 | 3.7982 | 1.91s | `0x761f13bbe4240d3e` |
| `HighSpeed` | Discrete | 18 | 265.10 | 3.7721 | 1.94s | `0x158ee1beec677975` | 575.95 | 1.7363 | 0.88s | `0x761f13bbe4240d3e` |
| `HighSpeed` | LinearCast | 1 | 85.72 | 11.6663 | 5.84s | `0x158ee1beec677975` | 277.27 | 3.6066 | 1.81s | `0x761f13bbe4240d3e` |
| `HighSpeed` | LinearCast | 18 | 245.03 | 4.0811 | 2.06s | `0x158ee1beec677975` | 715.49 | 1.3976 | 0.71s | `0x761f13bbe4240d3e` |

*Note: `HighSpeedScene.h` hardcodes `dynamic_body_settings.mMotionQuality = EMotionQuality::LinearCast`, so `Discrete` and `LinearCast` produce identical hashes for `HighSpeed` (`0x158ee1beec677975` for f32, `0x761f13bbe4240d3e` for f64).*
*Note: `dist_f32` and `dist_f64` hashes are identical between `t=1` and `t=18` within each precision (confirming deterministic multithreading). Differences between f32 and f64 hashes are expected (different `Real` size and precision).*

## Interleaved Sanity Check (illustrating load variance)

Back-to-back interleaved re-runs while load average was `54.93 / 59.85 / 44.69` (33 `swift-frontend` jobs active):

| Scene | Quality | Threads | `dist_f32` steps/s (re-run) | `dist_f64` steps/s (re-run) | Hash match? |
|---|---|---:|---:|---:|---|
| `CharacterVirtual` | Discrete | 1 | 561.99 *(was 403.62)* | 491.07 *(was 690.09)* | Yes |
| `CharacterVirtual` | Discrete | 18 | 559.49 *(was 427.64)* | 654.25 *(was 595.38)* | Yes |
| `HighSpeed` | Discrete | 1 | 136.51 *(was 106.59)* | 158.35 *(was 263.28)* | Yes |
| `HighSpeed` | Discrete | 18 | 463.23 *(was 265.10)* | 464.31 *(was 575.95)* | Yes |
| `Pyramid` | LinearCast | 18 | 61.64 *(was 126.49)* | 60.35 *(was 281.74)* | Yes |
| `Ragdoll` | Discrete | 18 | 108.61 *(was 103.78)* | 190.24 *(was 167.35)* | Yes |

## Uncompleted Heavy Scenes (Deferred Due to Memory/Load Safety)

- **`LargeMesh`**: `LargeMeshScene::Load()` runs an unbounded loop constructing progressively larger `n = 500, 1000, 1500, ...` triangle grids until `MeshShapeSettings::Create()` fails (SubShapeID limit or memory exhaustion). During the initial run (`dist_f32 -s=LargeMesh -q=Discrete -t=1`), it ran for >6 minutes and reached **~8.9 GB RSS** (17.6% of RAM) before being canceled.
- **`MaxBodies`**: `MaxBodiesScene` allocates an **8,192 MB (8 GiB) `TempAllocator`** plus `PhysicsSystem::cMaxBodiesLimit = 8,388,608` (`BodyID::cMaxBodyIndex + 1 = 0x7fffff + 1`) dynamic box bodies. With 33 `swift-frontend` compiler processes active and `vm_stat` showing ~650 MB free (~12 GB inactive reclaimable), running `MaxBodies` risked heavy swap thrashing and was deferred.

## Quick Re-Run Command (when machine is idle)

```bash
python3 -u /Users/meldn/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/41b60ae8-a6ac-45c7-bdff-612ac25e5b39/scratch/run_perf.py
```
*(Wait: remove `LargeMesh` and optionally run `MaxBodies` separately with sufficient free RAM before invoking `run_perf.py`.)*

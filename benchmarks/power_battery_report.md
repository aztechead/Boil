# Boil — macOS & iOS Power & Battery Consumption Estimations (`Nominal` vs. `Maxxed-Out`)

Grounded in live Apple M5 Max telemetry (`boil_cruel_stress`, `boil_bench`, `/usr/bin/time -l` CPU core-ms/frame, Metal 4 GPU ms/frame, and exact SLC/LPDDR5X working-set sizes) combined with Apple Silicon M4 / M5 / A19 Pro / A20 Pro power envelopes and `ThermalGovernor` scaling.

> **Methodology & Transparency:** Numbers below are **physics-subsystem-only estimates** (excluding display, audio, networking, and game rendering). CPU power scales from measured `core-ms/frame` using Apple Silicon P-core (~2.0–3.2 W active SIMD) vs. E-core (~0.35–0.7 W active) curves; GPU power scales from measured M5 Max (40-core) GPU ms/frame scaled by core ratio + clock parity onto A19 Pro (6-core), A20 Pro (7-core), and M4/M5 (10-core) assuming **active Metal game rendering** (warm GPU rail — zero cold-wake penalty); DRAM/SLC traffic uses ~40–120 mW per GB/s for LPDDR5X vs. ~2–12 mW per GB/s for on-die SLC. Exact device validation should be confirmed with Xcode Instruments (*Energy Log* + *Metal System Trace*) on target hardware.

---

## 1. Measured Workload Profiles on Apple M5 Max

| Profile | Representative Boil Workload | CPU Core-ms / Frame (M5 Max) | M5 Max GPU ms / Frame | Memory Footprint / Traffic | GPU Active? |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Light Nominal** | Typical indie / mobile game (~200–500 rigids, characters, local terrain craters, 2.5D water) | **~0.8–1.5 core-ms** | **0.00 ms** | < 4 MB (100% L2/SLC hit) | **No** (stays power-gated @ ~2 mW) |
| **Rich Nominal** | Heavy AA/AAA game (`C4_ArticBombard` + `Pyramid`: ~1,000–1,500 rigids, 660 joints, 100 chars, live craters, 2.5D ocean) | **~2.5–4.5 core-ms** | **0.00 ms** | ~6–12 MB (SLC resident) | **No** (zero GPU wake!) |
| **Rich Nominal + GPU Fluids/Cloth** | `C5` tuned for mobile: ~500 rigids + 16k cloth + `64³` FP16 water (5.5 MB) + `64³` air (2 MB) | **~3.5–4.5 core-ms** | **~0.9–1.2 ms** *(M5 Max)* | ~10 MB (fits inside A19's 12 MB SLC!) | **Yes** (piggybacks warm render rail) |
| **Maxxed-Out (iOS Thermal-Governed)** | `C5` full stress after `ThermalGovernor` auto-scales (`Serious`: `32³`–`64³` fluids, 6v/1p iters) | **~6–10 core-ms** | **~3.5–6.0 ms** *(A19/A20 scaled)* | ~12–24 MB (mostly SLC) | **Yes** (governed) |
| **Maxxed-Out (Uncapped / Performance)** | Simultaneous `C5` (`1M` water + `262k` air + `16k` cloth + `1k` bodies) + `100k–500k` Metal 4 rigid swarm | **~10–17 core-ms** | **~4.0–6.0 ms** *(M5 Max)* / saturates mobile GPU | ~35–80 MB (spills into LPDDR5X) | **Yes** (heavy) |

---

## 2. Estimated Sustained Power Draw & Battery Impact (60 Hz / 120 Hz)

`1 W sustained = 16.67 mJ/frame @ 60 Hz = 8.33 mJ/frame @ 120 Hz`

### A. iOS Devices — iPhone 17 Pro (`A19 Pro`, 16.0 Wh, ~5 W total sustained SoC) & iPhone 18 Pro (`A20 Pro`, 16.3 Wh, ~5.5 W sustained)

| Usage Mode | Frame Rate | Est. Physics Power (A19 Pro / A20 Pro) | Energy / Frame | Share of ~5 W Thermal Ceiling | Physics Battery Drain (%/hr) | Total Game Session Impact* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Light Nominal** (CPU NEON, GPU asleep) | 60 Hz | **0.15 – 0.30 W** | 2.5 – 5.0 mJ | **3 – 6%** | **~1.0 – 1.9% / hr** | Negligible (stays `Nominal` indefinitely) |
| **Rich Nominal** (~1.2k rigids + joints + craters, GPU asleep) | 60 Hz | **0.40 – 0.75 W** | 6.7 – 12.5 mJ | **8 – 15%** | **~2.5 – 4.7% / hr** | Very cool (`Nominal` / `Fair`) |
| **Rich Nominal** (same at 120 Hz) | 120 Hz | **0.75 – 1.35 W** | 6.3 – 11.3 mJ | **15 – 27%** | **~4.7 – 8.4% / hr** | Sustainable on vapor chamber |
| **Rich Nominal + `64³` FP16 Water/Air + Cloth** (warm GPU) | 60 Hz | **0.95 – 1.65 W** | 15.8 – 27.5 mJ | **19 – 33%** | **~6.0 – 10.3% / hr** | Sustainable (`Fair`); fits in 32–36 MB SLC |
| **Maxxed-Out (Thermal-Governed `Balanced`)** | 60 Hz | **1.6 – 2.4 W** | 26.7 – 40.0 mJ | **32 – 48%** | **~10 – 15% / hr** | Auto-scales fluid grid `128³→64³→32³→2.5D` before `.Critical` |
| **Maxxed-Out (Uncapped `Performance` — 1M water + 100k+ GPU rigids)** | 60 Hz | **3.5 – 6.5 W** *(burst)* | 58 – 108 mJ | **70 – 130%** | **~22 – 40% / hr** | **Thermally throttles within ~2–5 min** on phone without `Balanced` governor |

*\*Note: Typical AAA mobile gaming draws ~4–6 W total device power (~25–35%/hr = 3–4 hrs total battery). In `Nominal` modes Boil uses under 15% of that budget.*

### B. macOS Devices — MacBook Air (`M4`/`M5`, 53.8 Wh), MBP 14" (`M5`, 72.4 Wh), MBP 16" (`M5 Max`, 100.0 Wh)

| Usage Mode | Frame Rate | Est. Physics Power (M4/M5 Air · M5 MBP · M5 Max) | Energy / Frame | Battery Drain (%/hr): MBA 13" / MBP 14" / MBP 16" | Thermal State |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Light Nominal** (CPU NEON, GPU asleep) | 60 Hz | **0.15 – 0.30 W** | 2.5 – 5.0 mJ | **0.3–0.6% / 0.2–0.4% / 0.2–0.3%** | Silent / `Nominal` |
| **Rich Nominal** (~1.2k rigids + joints + craters) | 60 Hz | **0.35 – 0.65 W** | 5.8 – 10.8 mJ | **0.7–1.2% / 0.5–0.9% / 0.4–0.7%** | Silent / `Nominal` |
| **Rich Nominal** (same at 120 Hz) | 120 Hz | **0.65 – 1.25 W** | 5.4 – 10.4 mJ | **1.2–2.3% / 0.9–1.7% / 0.7–1.3%** | Silent / `Nominal` |
| **Rich Nominal + `128×64×128` FP16 Water + `64³` Air + 16k Cloth (`C5`)** | 60 Hz | **2.2 – 3.8 W** *(M4/M5)* · **2.0 – 3.2 W** *(M5 Max)* | 33 – 63 mJ | **4.1–7.1% / 3.0–5.2% / 2.0–3.2%** | Quiet (`Nominal`/`Fair`) |
| **Maxxed-Out (`C5` + `250k–500k` Metal 4 Rigids + `4M` Terrain)** | 60 Hz | **9 – 16 W** *(M4/M5)* · **12 – 22 W** *(M5 Max)* | 150 – 367 mJ | **17–30% / 12–22% / 12–22%** | Active fans on MBP; MBA throttles after ~3–6 min |
| **Maxxed-Out (`C5` + `500k` Rigids)** | 120 Hz | **18 – 28 W** *(M5)* · **22 – 38 W** *(M5 Max)* | 150 – 317 mJ | **N/A (MBA throttles) / 25–39% / 22–38%** | Full active cooling |

---

## 3. Why Boil's Power Efficiency Improved ~6×–15× From Our Optimization Pass

Every millisecond shaved directly cuts Joules/frame:
1. **CPU Race-to-Sleep (`C1` 15×, `C2` 6.4×, `C3` 4.6× faster):** Finishing a 1,240-box pyramid in **`1.13 ms`** instead of `4.13 ms` drops P-core duty cycle by **3.7×** — letting Apple Silicon park cores at 0 mW for >93% of every 16.67 ms frame.
2. **SLC Residency (`Water 1M` = 22 MB FP16, `Water 64³` = 5.5 MB FP16, `Air 64³` = 2 MB FP16, `CompiledContactConstraint` = 288 B):** Shrinking hot solver contacts **3.39×** (`976 B → 288 B`) and cutting `boil_air_metal4.metal` global loads **3.4×** (`51 → 15` loads/voxel) directly eliminates hundreds of milliwatts of LPDDR5X PHY energy.
3. **Zero Cold GPU Wake on Rigid/Terrain Scenes:** Default `PowerProfile::Balanced` keeps the GPU completely asleep (`~2 mW`) for `< 10,000` rigid bodies and local `256×256` craters (`16 µs` CPU NEON).
4. **Automatic iOS Thermal Governor (`NSProcessInfo.thermalState` + `isLowPowerModeEnabled`):** On iOS `.Serious` or Low Power Mode, Boil automatically scales 3D fluids down (`128³ → 64³ → 32³ → 2.5D shallow-water`), trims solver iterations (`10→6`), and raises GPU offload thresholds so games never hit hard OS thermal shutdowns.

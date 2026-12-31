# Boil Physics Showcase — Blood `0.0.28`

A lightweight standalone native macOS showcase application written in Blood `0.0.28` that links directly against Boil's stable C11 ABI (`include/boil/boil_c.h` + `libboil.a`).

## Showcase Scenes

1. **Box Pyramid & `LinearCast` Cannonball** — 6-layer box pyramid (`21` dynamic boxes) on a static plane with a `120 m/s` `LinearCast` cannonball action.
2. **Impact-Driven Deformable Terrain** — `32×32` deformable heightfield terrain, falling boulders, `50 kJ` asteroid crater carving, and real-time 32-point raycasted height cross-section.
3. **2-Way Water Hydrodynamics** — Water tank (`surface_y = 0 m`, `1000 kg/m³`) with floating wooden crates (`450 kg/m³`), sinking steel blocks (`1800 kg/m³`), and interactive crate drops.
4. **Planetary Atmosphere & `10¹⁵ m` Interstellar Ray** — Earth atmosphere probe descending from `200 km` vacuum (`0.000 kg/m³`) through `8.5 km` (`0.451 kg/m³`) to sea level (`1.225 kg/m³`), plus live `10¹⁵ m` raycast lock via `boil_query_ray`.

## Running

```bash
# Interactive native macOS GUI (960x640, 60 Hz)
./examples/blood_showcase/run.sh

# Headless CLI verification (steps all 4 scenes for 60 frames and prints telemetry)
./examples/blood_showcase/run.sh --headless
```

`run.sh` syncs `libboil.a` and `boil.metallib` from `.build/release/` into `examples/blood_showcase/vendor/lib/` (gitignored by `examples/blood_showcase/.gitignore`) before launching Blood.

## Development & Tests

```bash
cd examples/blood_showcase
blood check
blood test
blood build --release
```

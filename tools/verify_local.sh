#!/usr/bin/env bash
# Boil Physics Engine — One-Command Apple Silicon Local Verification Runner
# SPDX-License-Identifier: MIT

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMAKE_BUILD_DIR="${ROOT_DIR}/.build/cmake-release"
DEBUG_DIR="${ROOT_DIR}/.build/out/Products/Debug"
HEADERS_DIR="${ROOT_DIR}/dist/Boil.xcframework/macos-arm64/Headers"
METALLIB_PATH="${ROOT_DIR}/dist/boil.metallib"
BUILD_IOS=0
FORCE_IOS=0
MACOS_ONLY=0
DEVICE_UDID=""
SKIP_GUI=0

while [[ $# -gt 0 ]]; do
	case "$1" in
		--ios)
			FORCE_IOS=1
			MACOS_ONLY=0
			shift
			;;
		--macos-only)
			MACOS_ONLY=1
			FORCE_IOS=0
			shift
			;;
		--device)
			if [[ $# -lt 2 || -z "$2" ]]; then
				echo "Error: --device requires a non-empty UDID." >&2
				exit 1
			fi
			DEVICE_UDID="$2"
			FORCE_IOS=1
			MACOS_ONLY=0
			shift 2
			;;
		--skip-gui)
			SKIP_GUI=1
			shift
			;;
		-h|--help)
			cat <<'EOF'
Usage: ./tools/verify_local.sh [--ios | --macos-only] [--device <UDID>] [--skip-gui]

Runs the full 9-stage Apple Silicon local verification pipeline:
  1. Architecture & ontology lint (strict, warnings as errors)
  2. Zero-build invariant suites (--suite all)
  3. Clean CMake Release build (.build/cmake-release) & CTest
  4. XCFramework packaging (all 3 Apple Silicon slices when iOS SDK is available)
  5. Strict C11 & Clang module (@import BoilC;) syntax verification
  6. Swift 6 strict build (warnings as errors) & Metal-validated swift test
  7. Release BoilShowcaseApp --headless --steps 180 (+ optional 3s GUI smoke)
  8. Live compile & execute of all 5 skills/boil/examples/*.swift recipes
  9. External SwiftPM consumer app smoke test (Boil + BoilMetal4 + 3D GPU water)

Options:
  --ios            Force building macos-arm64, ios-arm64, and ios-arm64-simulator slices (default when iphoneos SDK is installed).
  --macos-only     Build only the macos-arm64 XCFramework slice for fast inner loops.
  --device <UDID>  Implies --ios and verifies xcodebuild for the specified physical device.
  --skip-gui       Skip the 3-second interactive GUI smoke check in stage 7.
  -h, --help       Show this help text.
EOF
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 1
			;;
	esac
done

if [[ "${FORCE_IOS}" -eq 1 ]]; then
	BUILD_IOS=1
elif [[ "${MACOS_ONLY}" -eq 1 ]]; then
	BUILD_IOS=0
elif xcrun --sdk iphoneos --show-sdk-path >/dev/null 2>&1; then
	BUILD_IOS=1
else
	BUILD_IOS=0
	echo "Note: iphoneos SDK unavailable; defaulting to macOS arm64 slice only."
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/boil_verify.XXXXXX")"
MODCACHE_DIR="${TMP_DIR}/modcache"
GUI_PID=""

cleanup() {
	if [[ -n "${GUI_PID}" ]] && kill -0 "${GUI_PID}" 2>/dev/null; then
		kill -TERM "${GUI_PID}" 2>/dev/null || true
		wait "${GUI_PID}" 2>/dev/null || true
	fi
	rm -rf "${TMP_DIR}"
}
trap cleanup EXIT INT TERM

now_sec() {
	python3 -c 'import time; print(f"{time.monotonic():.3f}")'
}

elapsed_sec() {
	python3 -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}s")' "$1" "$2"
}

begin_stage() {
	local num="$1"
	local title="$2"
	echo ""
	echo "==> [${num}/9] ${title}"
	STAGE_START="$(now_sec)"
}

end_stage() {
	local num="$1"
	local stage_end
	stage_end="$(now_sec)"
	echo "    [${num}/9] PASS ($(elapsed_sec "${STAGE_START}" "${stage_end}"))"
}

cd "${ROOT_DIR}"
TOTAL_START="$(now_sec)"
echo "Boil Apple Silicon local verification starting in ${ROOT_DIR}"

# Stage 1: Architecture & ontology lint
begin_stage 1 "Architecture & ontology lint"
python3 tools/check_architecture.py --strict-no-legacy --fail-on-warnings
end_stage 1

# Stage 2: Zero-build invariant suites
begin_stage 2 "Zero-build invariant suites"
python3 tools/check_invariants.py --suite all
end_stage 2

# Stage 3: Clean CMake Release build & CTest
begin_stage 3 "Clean CMake Release build (.build/cmake-release) & CTest"
rm -rf "${CMAKE_BUILD_DIR}"
GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
	GENERATOR_ARGS=(-G Ninja)
fi
cmake -S "${ROOT_DIR}" -B "${CMAKE_BUILD_DIR}" "${GENERATOR_ARGS[@]}" \
	-DCMAKE_BUILD_TYPE=Release
cmake --build "${CMAKE_BUILD_DIR}" -j "$(sysctl -n hw.ncpu)"
python3 - "${CMAKE_BUILD_DIR}/boil.metallib" <<'EOF'
import pathlib, struct, sys
p = pathlib.Path(sys.argv[1])
b = p.read_bytes()
if len(b) < 20 or b[:4] != b"MTLB":
    raise SystemExit(f"Invalid MTLB header in {p}")
u16 = struct.unpack_from("<8H", b, 4)
plat, os_ver = u16[3], (u16[4], u16[5])
if plat != 0x8100 or os_ver > (15, 0):
    raise SystemExit(f"Unexpected metallib header in {p}: plat=0x{plat:04x}, os_ver={os_ver} (expected plat=0x8100, os_ver<=(15, 0))")
print(f"    Verified {p}: plat=0x{plat:04x}, os_ver={os_ver[0]}.{os_ver[1]}")
EOF
ctest --test-dir "${CMAKE_BUILD_DIR}" --output-on-failure
end_stage 3

# Stage 4: XCFramework packaging (all 3 slices by default when iphoneos SDK is available)
begin_stage 4 "XCFramework packaging"
if [[ "${BUILD_IOS}" -eq 1 ]]; then
	echo "    Building macos-arm64, ios-arm64, and ios-arm64-simulator slices (--ios)."
	./tools/build_xcframework.sh --ios
else
	echo "    Building macos-arm64 slice only (--macos-only / no iphoneos SDK)."
	./tools/build_xcframework.sh
fi
python3 - "${ROOT_DIR}/dist/Boil.xcframework" <<'EOF'
import pathlib, struct, sys
xcf = pathlib.Path(sys.argv[1])
expected = {
    "macos-arm64": (0x8100, (15, 0)),
    "ios-arm64": (0x8200, (18, 0)),
    "ios-arm64-simulator": (0x8700, (18, 0)),
}
libs = sorted(xcf.glob("*/boil.metallib"))
if not libs:
    raise SystemExit(f"No boil.metallib slices found under {xcf}")
for p in libs:
    slice_name = p.parent.name
    if slice_name not in expected:
        raise SystemExit(f"Unexpected XCFramework slice for metallib check: {slice_name}")
    exp_plat, max_os = expected[slice_name]
    b = p.read_bytes()
    if len(b) < 20 or b[:4] != b"MTLB":
        raise SystemExit(f"Invalid MTLB header in {p}")
    u16 = struct.unpack_from("<8H", b, 4)
    plat, os_ver = u16[3], (u16[4], u16[5])
    if plat != exp_plat or os_ver > max_os:
        raise SystemExit(
            f"Unexpected metallib header in {p}: plat=0x{plat:04x}, os_ver={os_ver} "
            f"(expected plat=0x{exp_plat:04x}, os_ver<={max_os})"
        )
    print(f"    Verified {slice_name}/boil.metallib: plat=0x{plat:04x}, os_ver={os_ver[0]}.{os_ver[1]}")
EOF
if [[ -n "${DEVICE_UDID}" ]]; then
	echo "    Verifying physical iOS device build for UDID ${DEVICE_UDID}"
	xcodebuild -scheme Boil-Package \
		-destination "id=${DEVICE_UDID}" \
		-derivedDataPath "${TMP_DIR}/xcode-device" \
		build
fi
end_stage 4

# Stage 5: Strict C11 & Clang module syntax verification
begin_stage 5 "Strict C11 & Clang module (@import BoilC;) verification"
if [[ ! -d "${HEADERS_DIR}" ]]; then
	echo "Error: missing XCFramework headers directory: ${HEADERS_DIR}" >&2
	exit 1
fi
mkdir -p "${MODCACHE_DIR}"

clang -std=c11 -Wall -Wextra -Wpedantic -Werror -fsyntax-only \
	-I "${HEADERS_DIR}" -x c - <<'EOF'
#include "boil_c.h"

_Static_assert(BOIL_C_ABI_VERSION == 2u, "Expected BOIL_C_ABI_VERSION == 2u");
_Static_assert(sizeof(BoilBodyRenderInstance) == 80u, "Expected 80-byte BoilBodyRenderInstance");

int main(void) {
	void *(*const fn_dev)(const BoilWorld *) = boil_world_get_metal_device;
	BoilStatus (*const fn_async)(BoilWorld *, bool) = boil_world_set_async_gpu_step;
	BoilStatus (*const fn_ev)(const BoilWorld *, void **, uint64_t *) = boil_world_get_gpu_sync_event;
	BoilStatus (*const fn_fence)(BoilWorld *, void *, uint64_t) = boil_world_set_gpu_read_fence;
	BoilStatus (*const fn_buf)(const BoilWorld *, uint32_t, BoilHandle, uint32_t, BoilDomainGpuBufferInfo *) =
		boil_world_get_domain_gpu_buffer;
	(void)fn_dev;
	(void)fn_async;
	(void)fn_ev;
	(void)fn_fence;
	(void)fn_buf;
	return 0;
}
EOF

clang -fmodules -fmodules-cache-path="${MODCACHE_DIR}" -Werror -fsyntax-only \
	-I "${HEADERS_DIR}" -x objective-c - <<'EOF'
@import BoilC;

_Static_assert(BOIL_C_ABI_VERSION == 2u, "Expected BOIL_C_ABI_VERSION == 2u");
_Static_assert(sizeof(BoilBodyRenderInstance) == 80u, "Expected 80-byte BoilBodyRenderInstance");

int main(void) {
	void *(*const fn_dev)(const BoilWorld *) = boil_world_get_metal_device;
	(void)fn_dev;
	return 0;
}
EOF
end_stage 5

# Stage 6: Swift 6 build & Metal-validated swift test
begin_stage 6 "Swift 6 build (-warnings-as-errors) & Metal-validated swift test"
swift build --build-tests -Xswiftc -warnings-as-errors
METAL_DEVICE_WRAPPER_TYPE=1 swift test
end_stage 6

# Stage 7: Release headless verification (+ optional 3s GUI smoke)
begin_stage 7 "Release BoilShowcaseApp headless verification (+ optional GUI smoke)"
METAL_DEVICE_WRAPPER_TYPE=1 swift run -c release BoilShowcaseApp --headless --steps 180
if [[ "${SKIP_GUI}" -eq 1 ]]; then
	echo "    Skipping 3s GUI smoke check (--skip-gui)."
elif [[ -n "${SSH_CONNECTION:-}" || -n "${SSH_TTY:-}" || "${CI:-}" == "true" ]]; then
	echo "    Skipping 3s GUI smoke check (SSH/CI non-GUI environment)."
elif ! pgrep -xq WindowServer 2>/dev/null; then
	echo "    Skipping 3s GUI smoke check (WindowServer not active)."
else
	echo "    Running 3s interactive GUI smoke check on .build/release/BoilShowcaseApp"
	METAL_DEVICE_WRAPPER_TYPE=1 "${ROOT_DIR}/.build/release/BoilShowcaseApp" >/dev/null 2>&1 &
	GUI_PID=$!
	sleep 3
	if ! kill -0 "${GUI_PID}" 2>/dev/null; then
		echo "Error: BoilShowcaseApp exited prematurely during 3s GUI smoke check." >&2
		GUI_PID=""
		exit 1
	fi
	kill -TERM "${GUI_PID}" 2>/dev/null || true
	wait "${GUI_PID}" 2>/dev/null || true
	GUI_PID=""
	echo "    GUI smoke check alive for 3s and terminated cleanly."
fi
end_stage 7

# Stage 8: Live compile & execute all 5 skills/boil/examples/*.swift recipes
begin_stage 8 "Compile & execute all 5 skills/boil/examples/*.swift recipes"
EXAMPLES_DIR="${TMP_DIR}/examples_smoke"
mkdir -p "${EXAMPLES_DIR}"
EXAMPLE_FILES=(
	"${ROOT_DIR}/skills/boil/examples/minimal_metal4_loop.swift"
	"${ROOT_DIR}/skills/boil/examples/floating_origin_space.swift"
	"${ROOT_DIR}/skills/boil/examples/terrain_water_gpu_sync.swift"
	"${ROOT_DIR}/skills/boil/examples/soft_fem_hair_render.swift"
	"${ROOT_DIR}/skills/boil/examples/swiftui_metal4_view.swift"
)
for ex in "${EXAMPLE_FILES[@]}"; do
	if [[ ! -f "${ex}" ]]; then
		echo "Error: missing skill example recipe: ${ex}" >&2
		exit 1
	fi
done

cat > "${EXAMPLES_DIR}/main.swift" <<'EOF'
// SPDX-License-Identifier: MIT
import Boil
import BoilMetal4
import Foundation

do {
	let space = try runFloatingOriginSpaceExample()
	guard space.rayHit.hit, space.probeProperTime > 0.0, space.probeProperTime < 1.0 else {
		fatalError("floating_origin_space invariant failed: hit=\(space.rayHit.hit), properTime=\(space.probeProperTime)")
	}

	let softFrame = try buildSoftFemHairFrame()
	guard softFrame.dynamicMeshes.count == 1, softFrame.polylines.count == 2 else {
		fatalError("soft_fem_hair_render invariant failed: meshes=\(softFrame.dynamicMeshes.count), polylines=\(softFrame.polylines.count)")
	}

	guard #available(macOS 26.0, iOS 26.0, *) else {
		fputs("Skill examples smoke requires macOS 26.0+ / iOS 26.0+ for Metal 4+ recipes.\n", stderr)
		exit(1)
	}

	let minimal = try runMinimalMetal4Loop(width: 320, height: 180)
	guard minimal.copiedInstanceCount >= 9, minimal.capture.nonBackgroundPixelCount > 0 else {
		fatalError("minimal_metal4_loop invariant failed: instances=\(minimal.copiedInstanceCount), pixels=\(minimal.capture.nonBackgroundPixelCount)")
	}

	let terrainWater = try runTerrainWaterGpuSyncExample(preferredProfile: .balanced)
	guard terrainWater.hashMatched, terrainWater.crater.excavatedVolume > 0.0, terrainWater.excavatedTunnelM3 > 0.0 else {
		fatalError("terrain_water_gpu_sync invariant failed: hashMatched=\(terrainWater.hashMatched), crater=\(terrainWater.crater.excavatedVolume), tunnel=\(terrainWater.excavatedTunnelM3)")
	}

	let uiWorld = try BoilWorld(desc: WorldDesc(maxBodies: 16, maxContacts: 64, enableMetalGPU: false))
	let controller = try BoilViewportController(world: uiWorld)
	_ = BoilMetal4Viewport(controller: controller)
	_ = BoilMacMetal4View.self

	print(
		"Skill examples smoke PASS: instances=\(minimal.copiedInstanceCount), "
			+ "pixels=\(minimal.capture.nonBackgroundPixelCount), "
			+ "properTime=\(String(format: "%.3f", space.probeProperTime)), "
			+ "ckptBytes=\(terrainWater.checkpointBytes), "
			+ "meshes=\(softFrame.dynamicMeshes.count), polylines=\(softFrame.polylines.count)"
	)
} catch {
	fputs("Skill examples smoke FAILED: \(error)\n", stderr)
	exit(1)
}
EOF

xcrun swiftc -swift-version 6 -warnings-as-errors \
	-module-name BoilSkillExamplesSmoke \
	-I "${DEBUG_DIR}" \
	-I "${DEBUG_DIR}/include" \
	-Xcc -fmodules-cache-path="${MODCACHE_DIR}" \
	"${EXAMPLE_FILES[@]}" \
	"${EXAMPLES_DIR}/main.swift" \
	"${DEBUG_DIR}/Boil.o" \
	"${DEBUG_DIR}/BoilMetal4.o" \
	"${DEBUG_DIR}/libBoilC.a" \
	-lc++ \
	-framework Metal \
	-framework Foundation \
	-framework QuartzCore \
	-framework SwiftUI \
	-framework AppKit \
	-o "${EXAMPLES_DIR}/examples_smoke"

BOIL_METALLIB_PATH="${METALLIB_PATH}" METAL_DEVICE_WRAPPER_TYPE=1 "${EXAMPLES_DIR}/examples_smoke"
end_stage 8

# Stage 9: External SwiftPM consumer app smoke test
begin_stage 9 "External SwiftPM consumer app smoke test"
CONSUMER_DIR="${TMP_DIR}/consumer"
BOIL_PKG_ID="$(basename "${ROOT_DIR}" | tr '[:upper:]' '[:lower:]')"
mkdir -p "${CONSUMER_DIR}/Sources/ConsumerSmoke"

cat > "${CONSUMER_DIR}/Package.swift" <<EOF
// swift-tools-version: 6.2
import PackageDescription

let package = Package(
	name: "BoilExternalConsumerSmoke",
	platforms: [.macOS(.v15), .iOS(.v18)],
	dependencies: [
		.package(path: "${ROOT_DIR}"),
	],
	targets: [
		.executableTarget(
			name: "ConsumerSmoke",
			dependencies: [
				.product(name: "Boil", package: "${BOIL_PKG_ID}"),
				.product(name: "BoilMetal4", package: "${BOIL_PKG_ID}"),
			]
		),
	],
	swiftLanguageModes: [.v6]
)
EOF

cat > "${CONSUMER_DIR}/Sources/ConsumerSmoke/main.swift" <<'EOF'
// SPDX-License-Identifier: MIT
import Boil
import BoilMetal4
import Foundation
import simd

do {
	guard let metallibPath = BoilMetallibLocator.locate() else {
		fatalError("boil.metallib not found via BoilMetallibLocator")
	}

	let world = try BoilWorld(desc: WorldDesc(
		maxBodies: 128,
		maxContacts: 512,
		powerProfile: .performance,
		enableMetalGPU: true,
		gpuRenderActive: true,
		metallibPath: metallibPath
	))
	let gpuStatus = try world.gpuStatus()
	guard gpuStatus.libraryLoaded else {
		fatalError(
			"Expected boil.metallib to load (path=\(metallibPath), metalReady=\(gpuStatus.metalReady), libraryLoaded=\(gpuStatus.libraryLoaded))"
		)
	}

	let floorShape = try world.createBoxShape(halfExtents: Vec3f(x: 16.0, y: 0.5, z: 16.0))
	_ = try world.createBody(BodyDesc(
		shape: floorShape,
		position: WorldPos.meters(0.0, -0.5, 0.0),
		motionType: .static
	))
	let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.6, y: 0.6, z: 0.6))
	_ = try world.createBody(BodyDesc(
		shape: boxShape,
		position: WorldPos.meters(0.0, 2.5, 0.0),
		mass: 4.0,
		userData: 0x0044_AAFF
	))

	let water = try world.createWater(
		origin: WorldPos.meters(-16.0, 0.0, -16.0),
		cellSize: 1.0,
		dimX: 32,
		dimY: 16,
		dimZ: 32,
		surfaceY: 1.0,
		density: 1_000.0,
		enable3DGPU: true
	)
	try world.setAsyncGpuStep(true)
	guard world.isAsyncGpuStepEnabled else {
		fatalError("Expected async GPU step to be enabled")
	}
	world.optimizeBroadphase()

	if #available(macOS 26.0, iOS 26.0, *) {
		let context = try Metal4DeviceContext(world: world, label: "ExternalConsumerSmoke")
		guard context.matchesWorldDevice(world) else {
			fatalError("Expected Metal4DeviceContext(world:) to share Boil's MTLDevice")
		}
		let renderer = try Metal4SceneRenderer(context: context)
		let clock = FixedTimestepClock(fixedDt: 1.0 / 60.0)
		let interpolator = PoseInterpolator(initialCapacity: 32)
		let camera = FloatingOriginCamera(
			origin: WorldPos.meters(0.0, 1.5, 0.0),
			yaw: 0.55,
			pitch: 0.36,
			distance: 20.0
		)
		try interpolator.captureInitial(world: world, cameraOrigin: camera.origin)

		var now = 0.0
		_ = clock.advance(nowSeconds: now)
		var lastAlpha: Float = 1.0
		for _ in 0..<8 {
			now += 1.0 / 60.0
			let tick = clock.advance(nowSeconds: now)
			for _ in 0..<tick.stepsToRun {
				try world.step(dt: clock.fixedDt, substeps: 1)
				try interpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
			}
			lastAlpha = tick.interpolationAlpha
		}

		let frame = Metal4FrameDescriptor(
			camera: camera,
			waters: [Metal4WaterOverlay(waterHandle: water, useDirect3DGpuVelocity: true)],
			timeSeconds: Float(now),
			interpolationAlpha: lastAlpha
		)
		let capture = try renderer.renderOffscreen(
			world: world,
			frame: frame,
			width: 320,
			height: 180,
			poseInterpolator: interpolator
		)
		try world.waitGpuIdle()

		guard capture.stats.lastGpuError == nil else {
			fatalError("Unexpected GPU error: \(capture.stats.lastGpuError ?? "")")
		}
		guard capture.stats.usedDirectGpuBuffer, capture.stats.waitedOnBoilSyncEvent else {
			fatalError("Expected direct 3D GPU water handoff (direct=\(capture.stats.usedDirectGpuBuffer), waited=\(capture.stats.waitedOnBoilSyncEvent))")
		}
		guard capture.nonBackgroundPixelCount > 200 else {
			fatalError("Too few rendered pixels in external consumer smoke: \(capture.nonBackgroundPixelCount)")
		}

		print(
			"External consumer smoke PASS: metallib=\(metallibPath), "
				+ "libraryLoaded=\(gpuStatus.libraryLoaded), "
				+ "pixels=\(capture.nonBackgroundPixelCount), "
				+ "instances=\(capture.stats.instanceCount), "
				+ "directGpu=\(capture.stats.usedDirectGpuBuffer), "
				+ "syncWait=\(capture.stats.waitedOnBoilSyncEvent)"
		)
	} else {
		fputs("External consumer smoke requires macOS 26.0+ / iOS 26.0+ for Metal 4+.\n", stderr)
		exit(1)
	}
} catch {
	fputs("External consumer smoke FAILED: \(error)\n", stderr)
	exit(1)
}
EOF

(
	cd "${CONSUMER_DIR}"
	swift build -Xswiftc -warnings-as-errors
	CONSUMER_BIN_DIR="$(swift build --show-bin-path)"
	cp -f "${ROOT_DIR}/dist/Boil.xcframework/macos-arm64/boil.metallib" "${CONSUMER_BIN_DIR}/boil.metallib"
	METAL_DEVICE_WRAPPER_TYPE=1 swift run --skip-build
)
end_stage 9

TOTAL_END="$(now_sec)"
echo ""
echo "Boil Apple Silicon local verification PASSED (9/9 stages in $(elapsed_sec "${TOTAL_START}" "${TOTAL_END}"))."

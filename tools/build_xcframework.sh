#!/usr/bin/env bash
# Boil Physics Engine — Build Apple Silicon XCFramework (macOS + optional iOS)
# SPDX-License-Identifier: MIT

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
WORK_DIR="${ROOT_DIR}/.build/xcframework"
CONFIG="Release"
TARGET_CPU="apple-m1"
BUILD_IOS=0

while [[ $# -gt 0 ]]; do
	case "$1" in
		--ios) BUILD_IOS=1; shift ;;
		--config) CONFIG="$2"; shift 2 ;;
		--cpu) TARGET_CPU="$2"; shift 2 ;;
		--out) DIST_DIR="$2"; shift 2 ;;
		-h|--help)
			echo "Usage: $0 [--ios] [--config Release|Debug] [--cpu apple-m1|apple-m4|apple-m5] [--out <dir>]"
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 1
			;;
	esac
done

SHADERS=(
	"boil_smoke"
	"boil_rigid_batch"
	"boil_xpbd_hair"
	"boil_terrain_metal4"
	"boil_water_metal4"
	"boil_air_metal4"
)

compile_metallib() {
	local sdk="$1"
	local deploy_target="$2"
	local out_dir="$3"
	local min_flag=""
	case "${sdk}" in
		macosx) min_flag="-mmacosx-version-min=${deploy_target}" ;;
		iphoneos) min_flag="-mios-version-min=${deploy_target}" ;;
		iphonesimulator) min_flag="-miphonesimulator-version-min=${deploy_target}" ;;
		*)
			echo "Unsupported Metal SDK: ${sdk}" >&2
			exit 1
			;;
	esac
	local air_dir="${out_dir}/air"
	local air_files=()
	mkdir -p "${air_dir}"
	for name in "${SHADERS[@]}"; do
		local src="${ROOT_DIR}/shaders/${name}.metal"
		local air="${air_dir}/${name}.air"
		xcrun -sdk "${sdk}" metal -std=metal3.2 "${min_flag}" -O2 \
			-I "${ROOT_DIR}/include" -I "${ROOT_DIR}/shaders" \
			-c "${src}" -o "${air}"
		air_files+=("${air}")
	done
	xcrun -sdk "${sdk}" metallib "${air_files[@]}" -o "${out_dir}/boil.metallib"
}

stage_headers() {
	local headers_dir="$1"
	rm -rf "${headers_dir}"
	mkdir -p "${headers_dir}"
	cp "${ROOT_DIR}/include/boil/boil_c.h" "${headers_dir}/boil_c.h"
	cp "${ROOT_DIR}/include/boil/boil_c_ext.h" "${headers_dir}/boil_c_ext.h"
	cp "${ROOT_DIR}/include/boil/boil_c_gpu.h" "${headers_dir}/boil_c_gpu.h"
	cp "${ROOT_DIR}/include/boil/module.modulemap" "${headers_dir}/module.modulemap"
}

build_slice() {
	local slice_name="$1"
	local sdk="$2"
	local sys_name="$3"
	local deploy_target="$4"
	local slice_dir="${WORK_DIR}/${slice_name}"
	local build_dir="${slice_dir}/cmake"
	local headers_dir="${slice_dir}/headers"
	local metallib_dir="${slice_dir}/metal"

	echo "==> Building Boil slice: ${slice_name} (${sdk}, ${CONFIG}, ${TARGET_CPU})"
	mkdir -p "${build_dir}" "${metallib_dir}"
	cmake -S "${ROOT_DIR}" -B "${build_dir}" \
		-DCMAKE_BUILD_TYPE="${CONFIG}" \
		-DCMAKE_SYSTEM_NAME="${sys_name}" \
		-DCMAKE_OSX_SYSROOT="${sdk}" \
		-DCMAKE_OSX_ARCHITECTURES=arm64 \
		-DCMAKE_OSX_DEPLOYMENT_TARGET="${deploy_target}" \
		-DBOIL_TARGET_CPU="${TARGET_CPU}" \
		-DBOIL_ENABLE_LTO=OFF \
		-DBOIL_BUILD_TESTS=OFF \
		-DBOIL_BUILD_BENCHMARKS=OFF
	cmake --build "${build_dir}" --target boil -j "$(sysctl -n hw.ncpu)"

	compile_metallib "${sdk}" "${deploy_target}" "${metallib_dir}"
	stage_headers "${headers_dir}"

	XCF_ARGS+=(-library "${build_dir}/libboil.a" -headers "${headers_dir}")
	SLICE_METALLIBS+=("${slice_name}:${metallib_dir}/boil.metallib")
}

rm -rf "${WORK_DIR}" "${DIST_DIR}/Boil.xcframework"
mkdir -p "${DIST_DIR}" "${WORK_DIR}"

XCF_ARGS=()
SLICE_METALLIBS=()

build_slice "macos-arm64" "macosx" "Darwin" "15.0"

if [[ "${BUILD_IOS}" -eq 1 ]]; then
	build_slice "ios-arm64" "iphoneos" "iOS" "18.0"
	build_slice "ios-arm64-simulator" "iphonesimulator" "iOS" "18.0"
fi

echo "==> Packaging ${DIST_DIR}/Boil.xcframework"
xcodebuild -create-xcframework "${XCF_ARGS[@]}" -output "${DIST_DIR}/Boil.xcframework"

for entry in "${SLICE_METALLIBS[@]}"; do
	slice="${entry%%:*}"
	src_lib="${entry#*:}"
	if [[ "${slice}" == *-simulator ]]; then
		dest_dir="$(find "${DIST_DIR}/Boil.xcframework" -maxdepth 1 -type d -name "${slice}*" | head -n 1)"
	else
		dest_dir="$(find "${DIST_DIR}/Boil.xcframework" -maxdepth 1 -type d -name "${slice}*" ! -name "*-simulator" | head -n 1)"
	fi
	if [[ -n "${dest_dir}" ]]; then
		cp "${src_lib}" "${dest_dir}/boil.metallib"
	fi
done

cp "${WORK_DIR}/macos-arm64/metal/boil.metallib" "${DIST_DIR}/boil.metallib"
echo "==> Done: ${DIST_DIR}/Boil.xcframework"

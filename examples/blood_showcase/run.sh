#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.blood/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/.build/blood-lib"
VENDOR_DIR="$SCRIPT_DIR/vendor"
VENDOR_LIB="$VENDOR_DIR/lib"

if [[ -f "$BUILD_DIR/libboil.a" && -f "$BUILD_DIR/boil.metallib" ]]; then
    mkdir -p "$VENDOR_LIB"
    cp "$BUILD_DIR/libboil.a" "$VENDOR_LIB/libboil.a"
    cp "$BUILD_DIR/boil.metallib" "$VENDOR_DIR/boil.metallib"
    cp "$BUILD_DIR/boil.metallib" "$VENDOR_LIB/boil.metallib"
elif [[ ! -f "$VENDOR_LIB/libboil.a" || ! -f "$VENDOR_DIR/boil.metallib" ]]; then
    echo "Building Boil Mach-O static library for Blood FFI in $BUILD_DIR..."
    cmake -S "$REPO_ROOT" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
        -DBOIL_TARGET_CPU=apple-m4 \
        -DBOIL_ENABLE_LTO=OFF \
        -DBOIL_BUILD_TESTS=OFF \
        -DBOIL_BUILD_BENCHMARKS=OFF
    cmake --build "$BUILD_DIR" --target boil boil_shaders -j
    mkdir -p "$VENDOR_LIB"
    cp "$BUILD_DIR/libboil.a" "$VENDOR_LIB/libboil.a"
    cp "$BUILD_DIR/boil.metallib" "$VENDOR_DIR/boil.metallib"
    cp "$BUILD_DIR/boil.metallib" "$VENDOR_LIB/boil.metallib"
fi

cd "$SCRIPT_DIR"
exec blood run --release -- "$@"

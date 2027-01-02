#!/usr/bin/env python3
"""
Boil Zero-Build Regression Invariant Enforcer
---------------------------------------------
Codifies Boil's non-negotiable engineering invariants so CI catches regressions
in seconds without compiling C++, Metal, Swift, or Blood binaries.

Suites:
  - manifests    : Explicit CMake source/shader/test registration, compiler & determinism flags,
                   SwiftPM 6.2 / Metal 4+ layout, zero tracked build artifacts, zero legacy Jolt/Vulkan remnants.
  - abi          : 100% C11 declaration <-> extern "C" implementation parity, pure C11 header
                   hygiene, modulemap export, Blood FFI & 100% Swift binding parity, 80 B instance ABI lock.
  - discipline   : Simulation determinism hygiene, zero exceptions/RTTI in src/, BodyStore SoA
                   column parity & bloat ceiling, ThermalGovernor battery/solver guards,
                   interstellar cell-size lock, Metal kernel liveness, pure Metal 4+ Swift guard, SPDX headers.
  - proofs       : Presence & CMake registration of all mandatory proof/stress suites and all
                   19 Blood showcase scenes.
  - swift_skills : 8 Swift 6 + Metal 4+ exemplars, SwiftUI showcase app, Option B interop/clock/
                   interpolator wiring, executable verify_local.sh, BoilTests, progressive-disclosure
                   skills/boil/ inventory, zero broken relative markdown links, and AGENTS.md hygiene.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MIN_C11_ABI_FUNCTIONS = 279  # 194 core + 77 parity + 8 GPU interop
MIN_C11_ABI_VERSION = 2
FROZEN_CORE_ABI_SYMBOLS = (
    "boil_c_abi_version",
    "boil_world_desc_default",
    "boil_body_desc_default",
    "boil_world_create",
    "boil_world_destroy",
    "boil_world_step",
    "boil_world_state_hash",
    "boil_shape_create_sphere",
    "boil_shape_create_box",
    "boil_body_create",
    "boil_body_destroy",
    "boil_body_get_pose",
    "boil_body_get_velocity",
    "boil_joint_create",
    "boil_joint_destroy",
    "boil_terrain_create",
    "boil_terrain_apply_crater",
    "boil_water_create",
    "boil_water_sample",
    "boil_air_sample",
    "boil_query_ray",
    "boil_query_shape_cast_capsule_filtered",
    "boil_atmosphere_set_gas_and_gusts",
    "boil_water_create_ex",
    "boil_orbital_compute_elements",
    "boil_world_snapshot_render_instances",
    "boil_world_export_checkpoint",
    "boil_world_import_checkpoint",
    "boil_world_get_gpu_info",
    "boil_world_get_metal_device",
    "boil_world_set_async_gpu_step",
    "boil_world_get_gpu_sync_event",
    "boil_world_set_gpu_read_fence",
    "boil_world_get_domain_gpu_buffer",
    "boil_gpu_release_native_object",
)
PINNED_GPU_INTEROP_SYMBOLS = (
    "boil_world_get_metal_device",
    "boil_world_set_async_gpu_step",
    "boil_world_get_gpu_sync_event",
    "boil_world_set_gpu_read_fence",
    "boil_world_get_domain_gpu_buffer",
)
MAX_BODYSTORE_DENSE_SOA_COLUMNS = 47
EXPECTED_BLOOD_SCENE_COUNT = 19
MAX_SKILL_HUB_LOC = 250

MANDATORY_SWIFT_EXEMPLARS = [
    ("rigidCcdJoints", "swift/Sources/BoilExemplars/RigidCcdJointsExemplar.swift"),
    ("planetaryRoverSoil", "swift/Sources/BoilExemplars/PlanetaryRoverSoilExemplar.swift"),
    ("oceanHydrodynamics", "swift/Sources/BoilExemplars/OceanHydrodynamicsExemplar.swift"),
    ("aeroRocketThermal", "swift/Sources/BoilExemplars/AeroRocketThermalExemplar.swift"),
    ("continuumSoftFemHair", "swift/Sources/BoilExemplars/ContinuumSoftFemHairExemplar.swift"),
    ("spaceEvaFields", "swift/Sources/BoilExemplars/SpaceEvaFieldsExemplar.swift"),
    ("actorsRagdollQueries", "swift/Sources/BoilExemplars/ActorsRagdollQueriesExemplar.swift"),
    ("unifiedAppleSilicon", "swift/Sources/BoilExemplars/UnifiedAppleSiliconExemplar.swift"),
]

MANDATORY_SKILL_REFERENCES = [
    "skills/boil/references/architecture-and-apple-silicon.md",
    "skills/boil/references/metal4-swift-integration.md",
    "skills/boil/references/rigid-joints-and-queries.md",
    "skills/boil/references/space-frames-and-fields.md",
    "skills/boil/references/terrain-and-fluids.md",
    "skills/boil/references/soft-fem-hair-and-actors.md",
    "skills/boil/references/traps-checkpoints-and-ci.md",
]

MANDATORY_SKILL_EXAMPLES = [
    "skills/boil/examples/minimal_metal4_loop.swift",
    "skills/boil/examples/floating_origin_space.swift",
    "skills/boil/examples/terrain_water_gpu_sync.swift",
    "skills/boil/examples/soft_fem_hair_render.swift",
    "skills/boil/examples/swiftui_metal4_view.swift",
]

MANDATORY_PROOF_TESTS = [
    "tests/test_L1_scheduler.cpp",
    "tests/test_L4_ccd_queries.cpp",
    "tests/test_L7_c_api.cpp",
    "tests/test_collision_matrix_proofs.cpp",
    "tests/test_first_principles_e2e.cpp",
    "tests/test_audit_regressions.cpp",
    "tests/test_generational_primitives.cpp",
    "tests/test_emergent_physics_litmus.cpp",
    "tests/test_driftfall_parity_proofs.cpp",
    "tests/test_driftfall_2x_representative.cpp",
    "tests/test_universal_physics_proofs.cpp",
]

MANDATORY_BENCHMARKS = [
    "benchmarks/boil_bench.cpp",
    "benchmarks/boil_cruel_stress.cpp",
    "benchmarks/boil_driftfall_2x.cpp",
]

SIM_LAYERS = [
    "src/L2_geometry",
    "src/L3_matter",
    "src/L4_spatial",
    "src/L5_domains",
    "src/L5_actors",
    "src/L6_world",
]

SPDX_DIRS = ["include/boil", "src", "shaders", "swift", "skills/boil/examples"]
SOURCE_EXTS = {".h", ".hpp", ".cpp", ".inl", ".mm", ".m", ".metal", ".swift"}


def strip_line_comment(line: str) -> str:
    return line.split("//", 1)[0]


def strip_block_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def check_manifests() -> tuple[list[str], str]:
    errors: list[str] = []
    cmake_path = ROOT / "CMakeLists.txt"
    if not cmake_path.is_file():
        return (["[MANIFEST] Missing root CMakeLists.txt."], "manifests")
    cmake = cmake_path.read_text(encoding="utf-8")

    # 1. Explicit library source parity (no globbing, no forgotten files)
    disk_src = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "src").rglob("*")
        if p.is_file() and p.suffix in {".cpp", ".mm"}
    }
    cmake_src = set(re.findall(r"src/[A-Za-z0-9_./-]+\.(?:cpp|mm)", cmake))
    for missing in sorted(disk_src - cmake_src):
        errors.append(f"[MANIFEST] Library source not registered in CMakeLists.txt: {missing}")
    for stale in sorted(cmake_src - disk_src):
        errors.append(f"[MANIFEST] CMakeLists.txt references nonexistent library source: {stale}")

    # 2. Explicit Metal shader parity
    disk_shaders = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "shaders").glob("*.metal")
        if p.is_file()
    }
    cmake_shaders = set(re.findall(r"shaders/[A-Za-z0-9_.-]+\.metal", cmake))
    for missing in sorted(disk_shaders - cmake_shaders):
        errors.append(f"[MANIFEST] Metal shader not registered in CMakeLists.txt: {missing}")
    for stale in sorted(cmake_shaders - disk_shaders):
        errors.append(f"[MANIFEST] CMakeLists.txt references nonexistent Metal shader: {stale}")

    # 3. Explicit unit test parity
    disk_tests = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tests").glob("test_*.cpp")
        if p.is_file()
    }
    cmake_tests = set(re.findall(r"tests/test_[A-Za-z0-9_.-]+\.cpp", cmake))
    for missing in sorted(disk_tests - cmake_tests):
        errors.append(f"[MANIFEST] Unit test not registered in CMakeLists.txt: {missing}")
    for stale in sorted(cmake_tests - disk_tests):
        errors.append(f"[MANIFEST] CMakeLists.txt references nonexistent unit test: {stale}")

    # 4. Required compiler, determinism & Apple Silicon exclusivity flags
    required_cmake_tokens = [
        ("if(NOT APPLE)", "Apple platform exclusivity guard"),
        ("-Wall", "all warnings enabled"),
        ("-Wextra", "extra warnings enabled"),
        ("-Wpedantic", "pedantic standard conformance"),
        ("-Werror", "warnings as errors"),
        ("-fno-exceptions", "C++ exceptions disabled in engine"),
        ("-fno-rtti", "C++ RTTI disabled in engine"),
        ("-ffp-contract=off", "deterministic FP contraction disabled"),
        ("-fobjc-arc", "Objective-C++ ARC enabled on .mm files"),
        ("boil_arch_lint", "architecture lint registered in CTest"),
    ]
    for token, desc in required_cmake_tokens:
        if token not in cmake:
            errors.append(f"[FLAGS] CMakeLists.txt missing required guard '{token}' ({desc}).")

    if not re.search(r'option\s*\(\s*BOIL_DETERMINISTIC_FP\s+"[^"]*"\s+ON\s*\)', cmake):
        errors.append("[FLAGS] BOIL_DETERMINISTIC_FP must default to ON in CMakeLists.txt.")

    if not re.search(r'set\s*\(\s*BOIL_TARGET_CPU\s+"apple-m1"', cmake):
        errors.append(
            '[PORTABILITY] CMakeLists.txt must default BOIL_TARGET_CPU to "apple-m1" '
            "(portable across M1-M5 / A14-A20; pass -DBOIL_TARGET_CPU=apple-m5 only for local benchmarks)."
        )

    xcf_sh_path = ROOT / "tools/build_xcframework.sh"
    required_metal_min_flags = (
        "-mmacosx-version-min",
        "-mios-version-min",
        "-miphonesimulator-version-min",
    )
    for flag in required_metal_min_flags:
        if flag not in cmake:
            errors.append(f"[METAL] CMakeLists.txt missing required deployment-target flag '{flag}'.")
    if not xcf_sh_path.is_file():
        errors.append("[MANIFEST] Missing tools/build_xcframework.sh.")
    else:
        xcf_sh = xcf_sh_path.read_text(encoding="utf-8")
        if 'TARGET_CPU="apple-m1"' not in xcf_sh:
            errors.append(
                '[PORTABILITY] tools/build_xcframework.sh must default to TARGET_CPU="apple-m1" '
                "(portable across M1-M5 / A14-A20; pass --cpu apple-m5 only for local benchmarks)."
            )
        for flag in required_metal_min_flags:
            if flag not in xcf_sh:
                errors.append(f"[METAL] tools/build_xcframework.sh missing required deployment-target flag '{flag}'.")

    xcf_dist = ROOT / "dist/Boil.xcframework"
    if xcf_dist.is_dir():
        slice_expectations = (
            ("macos-arm64", 0x8100, (15, 0)),
            ("ios-arm64", 0x8200, (18, 0)),
            ("ios-arm64-simulator", 0x8700, (18, 0)),
        )
        for slice_name, expected_plat, max_os in slice_expectations:
            slice_dir = xcf_dist / slice_name
            if not slice_dir.is_dir():
                continue
            metallib = slice_dir / "boil.metallib"
            if not metallib.is_file():
                errors.append(f"[METAL] Missing boil.metallib in XCFramework slice: {metallib.relative_to(ROOT)}")
                continue
            data = metallib.read_bytes()
            if len(data) < 20 or data[:4] != b"MTLB":
                errors.append(f"[METAL] Invalid MTLB header in {metallib.relative_to(ROOT)}.")
                continue
            u16 = struct.unpack_from("<8H", data, 4)
            plat = u16[3]
            os_ver = (u16[4], u16[5])
            if plat != expected_plat or os_ver > max_os:
                errors.append(
                    f"[METAL] {metallib.relative_to(ROOT)} has plat=0x{plat:04x}, os_ver={os_ver} "
                    f"(expected plat=0x{expected_plat:04x}, os_ver<={max_os})."
                )

    # 5. SwiftPM manifest consistency (Boil/BoilC: macOS 15+ / iOS 18+; Metal 4+ targets: @available OS 26+)
    pkg_path = ROOT / "Package.swift"
    if not pkg_path.is_file():
        errors.append("[MANIFEST] Missing Package.swift.")
    else:
        pkg = pkg_path.read_text(encoding="utf-8")
        required_pkg_tokens = [
            "swift-tools-version: 6.2",
            ".macOS(.v15)",
            ".iOS(.v18)",
            'path: "dist/Boil.xcframework"',
            'path: "swift/Sources/Boil"',
            'path: "swift/Sources/BoilMetal4"',
            'path: "swift/Sources/BoilExemplars"',
            'path: "swift/Sources/BoilShowcaseApp"',
            'path: "swift/Tests/BoilTests"',
            '.linkedFramework("Metal")',
            '.linkedLibrary("c++")',
            "swiftLanguageModes: [.v6]",
        ]
        for tok in required_pkg_tokens:
            if tok not in pkg:
                errors.append(f"[MANIFEST] Package.swift missing required entry: {tok}")

    # 6. Zero legacy Jolt/Vulkan artifacts & zero tracked build outputs
    for forbidden_dir in ["Jolt", "Build", ".github/actions/install-vulkan-linux", ".github/actions/install-vulkan-macos"]:
        if (ROOT / forbidden_dir).exists():
            errors.append(f"[LEGACY] Obsolete legacy directory must not exist: {forbidden_dir}")

    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        bad_exts = (".a", ".o", ".metallib", ".air", ".dylib", ".exe", ".dll", ".so")
        for path in tracked:
            if path.endswith(bad_exts) or path.startswith((".build/", "dist/")):
                errors.append(f"[HYGIENE] Tracked build artifact must not be committed: {path}")
    except (OSError, subprocess.SubprocessError):
        pass

    summary = (
        f"manifests: {len(disk_src)} sources, {len(disk_shaders)} shaders, "
        f"{len(disk_tests)} tests verified against CMakeLists.txt"
    )
    return errors, summary


def check_abi() -> tuple[list[str], str]:
    errors: list[str] = []
    c_hdr_paths = sorted((ROOT / "include/boil").glob("boil_c*.h"))
    root_hdr_path = ROOT / "include/boil/boil_c.h"
    if not root_hdr_path.is_file():
        return (["[ABI] Missing include/boil/boil_c.h."], "abi")

    expected_guards = {
        "boil_c.h": "BOIL_C_API_H",
        "boil_c_ext.h": "BOIL_C_EXT_H",
        "boil_c_gpu.h": "BOIL_C_GPU_H",
    }
    cpp_re = re.compile(r"\b(?:namespace|class|template|nullptr|constexpr|typename|static_cast|reinterpret_cast)\b|::")
    decl_set_all: set[str] = set()
    abi_ver = 0

    for hdr_path in c_hdr_paths:
        rel = hdr_path.relative_to(ROOT).as_posix()
        hdr_raw = hdr_path.read_text(encoding="utf-8")
        hdr = strip_block_comments(hdr_raw)

        # 1. Include guard, ABI version (on root header), extern "C" guards
        guard = expected_guards.get(hdr_path.name)
        if guard is not None:
            if f"#ifndef {guard}" not in hdr or f"#define {guard}" not in hdr:
                errors.append(f"[ABI] {rel} missing {guard} include guard.")
        if 'extern "C"' not in hdr or hdr.count("#ifdef __cplusplus") < 2:
            errors.append(f'[ABI] {rel} missing balanced #ifdef __cplusplus / extern "C" guards.')

        if hdr_path.name == "boil_c.h":
            ver_m = re.search(r"#define\s+BOIL_C_ABI_VERSION\s+(\d+)u?\b", hdr)
            abi_ver = int(ver_m.group(1)) if ver_m else 0
            if abi_ver < MIN_C11_ABI_VERSION:
                errors.append(f"[ABI] BOIL_C_ABI_VERSION is {abi_ver}, expected >= {MIN_C11_ABI_VERSION}.")
            for inc_name in ("boil_c_ext.h", "boil_c_gpu.h"):
                if f'#include "{inc_name}"' not in hdr:
                    errors.append(f'[ABI] include/boil/boil_c.h must include "{inc_name}".')

        # 2. Pure C11 check (no C++ keywords outside #ifdef __cplusplus)
        in_cpp_guard = False
        for idx, line in enumerate(hdr.splitlines(), start=1):
            s = strip_line_comment(line).strip()
            if s.startswith("#ifdef __cplusplus") or s.startswith("#if defined(__cplusplus)"):
                in_cpp_guard = True
                continue
            if in_cpp_guard and s.startswith("#endif"):
                in_cpp_guard = False
                continue
            if not in_cpp_guard:
                m = cpp_re.search(s)
                if m:
                    errors.append(f"[ABI] {rel}:{idx}: C++ construct '{m.group(0)}' outside #ifdef __cplusplus.")
                dm = re.search(r"\b(boil_[a-z0-9_]+)\s*\(", s)
                if dm and not s.startswith("#") and not s.startswith("typedef "):
                    if not re.match(r"^BOIL_C_API\s", s):
                        errors.append(f"[ABI] {rel}:{idx}: C11 declaration '{dm.group(1)}' missing BOIL_C_API visibility macro.")

        decl_set_all.update(re.findall(r"\b(boil_[a-z0-9_]+)\s*\(", hdr))

    # 3. 100% C11 declaration <-> implementation parity across all boil_c*.h headers
    decls = sorted(decl_set_all)
    if len(decls) < MIN_C11_ABI_FUNCTIONS:
        errors.append(
            f"[ABI] C11 ABI surface shrank to {len(decls)} functions (minimum expected: {MIN_C11_ABI_FUNCTIONS})."
        )
    for pinned in FROZEN_CORE_ABI_SYMBOLS:
        if pinned not in decl_set_all:
            errors.append(f"[ABI] Frozen core ABI symbol missing from boil_c*.h: {pinned}")

    defs: dict[str, list[str]] = {}
    def_re = re.compile(r"(?m)^[A-Za-z_][\w\s\*]*\b(boil_[a-z0-9_]+)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{")
    for cpp in sorted((ROOT / "src/L7_api").glob("boil_c_api*.cpp")):
        text = strip_block_comments(cpp.read_text(encoding="utf-8"))
        for m in def_re.finditer(text):
            defs.setdefault(m.group(1), []).append(cpp.name)

    decl_set, def_set = set(decls), set(defs)
    for missing in sorted(decl_set - def_set):
        errors.append(f"[ABI] Declared in boil_c*.h but missing implementation in src/L7_api/boil_c_api*.cpp: {missing}")
    for orphan in sorted(def_set - decl_set):
        errors.append(f"[ABI] Defined in src/L7_api/boil_c_api*.cpp but not declared in boil_c*.h: {orphan}")
    for fn, files in sorted(defs.items()):
        if len(files) > 1:
            errors.append(f"[ABI] Duplicate C11 ABI definition for '{fn}' across: {', '.join(files)}")

    # 4. Modulemap check
    mm_path = ROOT / "include/boil/module.modulemap"
    if not mm_path.is_file():
        errors.append("[ABI] Missing include/boil/module.modulemap.")
    else:
        mm = mm_path.read_text(encoding="utf-8")
        if "module BoilC" not in mm:
            errors.append("[ABI] include/boil/module.modulemap must define module BoilC.")
        for hdr_name in ("boil_c.h", "boil_c_ext.h", "boil_c_gpu.h"):
            if f'"{hdr_name}"' not in mm:
                errors.append(f'[ABI] include/boil/module.modulemap must export "{hdr_name}".')

    # 5. Blood FFI binding parity
    blood_ffi_path = ROOT / "examples/blood_showcase/src/boil_ffi.blood"
    blood_syms: list[str] = []
    if not blood_ffi_path.is_file():
        errors.append("[FFI] Missing examples/blood_showcase/src/boil_ffi.blood.")
    else:
        ffi = blood_ffi_path.read_text(encoding="utf-8")
        blood_syms = sorted(set(re.findall(r'=\s*"(boil_[a-z0-9_]+)"', ffi)))
        if not blood_syms:
            errors.append("[FFI] No linked boil_* symbols found in examples/blood_showcase/src/boil_ffi.blood.")
        for missing in sorted(set(blood_syms) - decl_set):
            errors.append(f"[FFI] Blood FFI binds '{missing}' which is missing from include/boil/boil_c*.h.")
        bver_m = re.search(r"BOIL_C_ABI_VERSION\s*:\s*u32\s*=\s*(\d+)u32", ffi)
        if not bver_m or int(bver_m.group(1)) != abi_ver:
            errors.append(
                f"[FFI] BOIL_C_ABI_VERSION mismatch between boil_c.h ({abi_ver}) and boil_ffi.blood."
            )

    # 6. Full modular Swift 6 wrapper parity (100% C11 ABI coverage across swift/Sources/Boil/*.swift)
    swift_dir = ROOT / "swift/Sources/Boil"
    swift_entry = swift_dir / "Boil.swift"
    swift_syms: list[str] = []
    if not swift_entry.is_file():
        errors.append("[FFI] Missing swift/Sources/Boil/Boil.swift.")
    else:
        swift_files = sorted(swift_dir.glob("*.swift"))
        found_syms: set[str] = set()
        for sf in swift_files:
            txt = strip_block_comments(sf.read_text(encoding="utf-8"))
            code = "\n".join(strip_line_comment(ln) for ln in txt.splitlines())
            found_syms.update(re.findall(r"\b(boil_[a-z0-9_]+)\s*\(", code))
        swift_syms = sorted(found_syms)
        for missing in sorted(found_syms - decl_set):
            errors.append(f"[FFI] Swift wrapper calls '{missing}' which is missing from include/boil/boil_c*.h.")
        for unwrapped in sorted(decl_set - found_syms):
            errors.append(f"[FFI] C11 ABI symbol '{unwrapped}' is not wrapped in swift/Sources/Boil/*.swift.")

    # 7. Binary 80-byte BoilBodyRenderInstance C11 <-> Metal 4 parity lock & zero-alloc snapshot guard
    v3_path = ROOT / "src/L7_api/boil_c_api_v3.cpp"
    v3_raw = v3_path.read_text(encoding="utf-8") if v3_path.is_file() else ""
    if not v3_path.is_file() or "static_assert(sizeof(BoilBodyRenderInstance) == 80u" not in v3_raw:
        errors.append("[ABI] src/L7_api/boil_c_api_v3.cpp missing static_assert(sizeof(BoilBodyRenderInstance) == 80u).")
    v3_code = "\n".join(strip_line_comment(ln) for ln in strip_block_comments(v3_raw).splitlines())
    if "TempBuffer<boil::BodyRenderInstance" in v3_code:
        errors.append(
            "[ABI] src/L7_api/boil_c_api_v3.cpp must not regress to TempBuffer<boil::BodyRenderInstance> "
            "(preserve zero-alloc direct unified-memory snapshot writes)."
        )
    renderer_path = ROOT / "swift/Sources/BoilMetal4/Metal4SceneRenderer.swift"
    if not renderer_path.is_file() or "MemoryLayout<BoilBodyRenderInstance>.stride == 80" not in renderer_path.read_text(encoding="utf-8"):
        errors.append("[ABI] swift/Sources/BoilMetal4/Metal4SceneRenderer.swift missing 80-byte BoilBodyRenderInstance stride precondition.")

    # 8. Pinned bidirectional Metal 4 GPU interop symbols in include/boil/boil_c_gpu.h
    gpu_hdr_path = ROOT / "include/boil/boil_c_gpu.h"
    if not gpu_hdr_path.is_file():
        errors.append("[ABI] Missing include/boil/boil_c_gpu.h.")
    else:
        gpu_hdr_code = "\n".join(
            strip_line_comment(ln) for ln in strip_block_comments(gpu_hdr_path.read_text(encoding="utf-8")).splitlines()
        )
        for sym in PINNED_GPU_INTEROP_SYMBOLS:
            if not re.search(rf"\b{re.escape(sym)}\s*\(", gpu_hdr_code):
                errors.append(f"[ABI] GPU interop symbol missing from include/boil/boil_c_gpu.h: {sym}")

    summary = (
        f"abi: {len(decls)}/{len(defs)} C11 ABI v{abi_ver} symbols matched, "
        f"{len(blood_syms)} Blood FFI & {len(swift_syms)}/{len(decls)} Swift bindings verified"
    )
    return errors, summary


def check_discipline() -> tuple[list[str], str]:
    errors: list[str] = []

    # 1. Determinism hygiene in simulation layers (L2..L6)
    det_re = re.compile(
        r"\b(?:std::unordered_map|std::unordered_set|std::random_device|std::rand|rand\s*\(|srand\s*\(|std::time\s*\()"
    )
    for d in SIM_LAYERS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in {".h", ".hpp", ".cpp", ".inl", ".mm"}:
                for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                    code = strip_line_comment(line)
                    m = det_re.search(code)
                    if m:
                        errors.append(
                            f"[DETERMINISM] {p.relative_to(ROOT)}:{idx}: nondeterministic primitive '{m.group(0)}'."
                        )

    # 2. Zero C++ exceptions / RTTI inside engine library (src/)
    exc_re = re.compile(r"\b(?:throw\s+|catch\s*\(|dynamic_cast\s*<|typeid\s*\()")
    for p in sorted((ROOT / "src").rglob("*")):
        if p.is_file() and p.suffix in {".h", ".hpp", ".cpp", ".inl", ".mm"}:
            for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                code = strip_line_comment(line)
                m = exc_re.search(code)
                if m:
                    errors.append(
                        f"[NO_EXC_RTTI] {p.relative_to(ROOT)}:{idx}: forbidden construct '{m.group(0)}' in engine src/."
                    )

    # 3. BodyStore SoA column parity & zero-bloat guardrail
    bs_path = ROOT / "src/L3_matter/body_store.hpp"
    if not bs_path.is_file():
        errors.append("[SOA] Missing src/L3_matter/body_store.hpp.")
    else:
        bs = bs_path.read_text(encoding="utf-8")
        tie_m = re.search(r"dense_columns\s*\(\s*\).*?std::tie\s*\((.*?)\)\s*;", bs, flags=re.S)
        if not tie_m:
            errors.append("[SOA] BodyStore::dense_columns() std::tie(...) not found.")
        else:
            tie_cols = re.findall(r"\bm_[a-z0-9_]+\b", tie_m.group(1))
            buf_cols = re.findall(r"core::AlignedBuffer<[^>]+>\s+(m_[a-z0-9_]+)\s*;", bs)
            non_dense_allowed = {"m_active_slots", "m_sparse_slots"}
            expected_dense = set(buf_cols) - non_dense_allowed
            tie_set = set(tie_cols)
            for missed in sorted(expected_dense - tie_set):
                errors.append(f"[SOA] BodyStore dense column '{missed}' missing from dense_columns() swap-remove list.")
            for unknown in sorted(tie_set - set(buf_cols)):
                errors.append(f"[SOA] BodyStore::dense_columns() lists unknown member '{unknown}'.")
            if len(tie_cols) != len(tie_set):
                errors.append("[SOA] Duplicate entries in BodyStore::dense_columns().")
            if len(tie_set) > MAX_BODYSTORE_DENSE_SOA_COLUMNS:
                errors.append(
                    f"[SOA] BodyStore dense SoA column count ({len(tie_set)}) exceeds zero-bloat cap "
                    f"({MAX_BODYSTORE_DENSE_SOA_COLUMNS}); store cold domain state in sparse tables instead."
                )

    # 4. ThermalGovernor battery discipline & unnerfed default solver quality
    tg_path = ROOT / "src/L1_substrate/thermal_governor.hpp"
    if not tg_path.is_file():
        errors.append("[BATTERY] Missing src/L1_substrate/thermal_governor.hpp.")
    else:
        tg = tg_path.read_text(encoding="utf-8")
        if not re.search(r"velocity_solver_iters\s*=\s*12u\s*;", tg):
            errors.append("[SOLVER] Default velocity_solver_iters must remain 12u in AdaptiveBudget.")
        if not re.search(r"position_solver_iters\s*=\s*3u\s*;", tg):
            errors.append("[SOLVER] Default position_solver_iters must remain 3u in AdaptiveBudget.")
        if not re.search(r"bool\s+allow_all_core_fanout\s*=\s*false\s*;", tg):
            errors.append("[BATTERY] AdaptiveBudget::allow_all_core_fanout must default to false.")
        fanout_m = re.search(r"budget\.allow_all_core_fanout\s*=\s*(.*?);", tg, flags=re.S)
        if not fanout_m:
            errors.append("[BATTERY] compute_adaptive_budget() must explicitly gate budget.allow_all_core_fanout.")
        else:
            expr = fanout_m.group(1)
            for req in ["PowerMode::Performance", "!low_power_mode", "ThermalLevel::Nominal", "ThermalLevel::Fair"]:
                if req not in expr:
                    errors.append(f"[BATTERY] allow_all_core_fanout gate missing required condition '{req}'.")

    # 5. Interstellar SpacePos cell size lock (4096 m)
    sc_path = ROOT / "src/L3_matter/space_coord.hpp"
    if not sc_path.is_file() or "kSpaceCellSize = 4096.0;" not in sc_path.read_text(encoding="utf-8"):
        errors.append("[SPACE] src/L3_matter/space_coord.hpp must lock kSpaceCellSize = 4096.0.")

    # 6. Metal 4 shader kernel liveness (every kernel void boil_* is referenced)
    kernels: list[tuple[str, str]] = []
    for p in sorted((ROOT / "shaders").glob("*.metal")):
        for m in re.finditer(r"\bkernel\s+void\s+(boil_[a-z0-9_]+)\s*\(", p.read_text(encoding="utf-8")):
            kernels.append((p.name, m.group(1)))
    corpus_parts: list[str] = []
    for d in ["src", "tests", "benchmarks"]:
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and p.suffix in {".h", ".hpp", ".cpp", ".mm", ".inl"}:
                corpus_parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n".join(corpus_parts)
    for fname, kname in kernels:
        if kname not in corpus:
            errors.append(f"[METAL] Unreferenced Metal kernel '{kname}' in shaders/{fname}.")

    # 7. Pure Metal 4+ ONLY enforcement across all Swift targets and skill examples
    legacy_mtl3_re = re.compile(
        r"\b(?:MTKView|MTLCommandQueue|MTLRenderCommandEncoder|MTLComputeCommandEncoder|"
        r"MTLBlitCommandEncoder|MTLRenderPassDescriptor|MTLRenderPipelineDescriptor)\b|"
        r"\.(?:makeCommandQueue|setVertexBuffer|setFragmentBuffer|addCompletedHandler)\s*\("
    )
    swift_mtl4_checked = 0
    for d in ["swift", "skills/boil/examples"]:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.swift")):
            swift_mtl4_checked += 1
            raw = strip_block_comments(p.read_text(encoding="utf-8", errors="replace"))
            for idx, line in enumerate(raw.splitlines(), start=1):
                code = strip_line_comment(line)
                m = legacy_mtl3_re.search(code)
                if m:
                    errors.append(
                        f"[METAL4_ONLY] {p.relative_to(ROOT)}:{idx}: forbidden legacy Metal 3 API '{m.group(0)}' in Swift code."
                    )

    # 8. SPDX license header discipline on all Boil library, shader, Swift & skill example files
    spdx_checked = 0
    for d in SPDX_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in SOURCE_EXTS:
                spdx_checked += 1
                head = "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:5])
                if "SPDX-License-Identifier:" not in head:
                    errors.append(f"[SPDX] Missing SPDX-License-Identifier header: {p.relative_to(ROOT)}")

    summary = (
        f"discipline: determinism, no-exc/rtti, BodyStore SoA (<={MAX_BODYSTORE_DENSE_SOA_COLUMNS}), "
        f"battery/solver gates, {len(kernels)} Metal kernels, {swift_mtl4_checked} Metal4-only Swift files, "
        f"{spdx_checked} SPDX headers verified"
    )
    return errors, summary


def check_proofs() -> tuple[list[str], str]:
    errors: list[str] = []
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

    for t in MANDATORY_PROOF_TESTS:
        p = ROOT / t
        if not p.is_file():
            errors.append(f"[PROOFS] Mandatory proof test missing on disk: {t}")
        elif t not in cmake:
            errors.append(f"[PROOFS] Mandatory proof test not registered in CMakeLists.txt: {t}")
        elif "TEST_CASE(" not in p.read_text(encoding="utf-8"):
            errors.append(f"[PROOFS] Mandatory proof test contains no TEST_CASE(): {t}")

    for b in MANDATORY_BENCHMARKS:
        p = ROOT / b
        if not p.is_file():
            errors.append(f"[PROOFS] Mandatory benchmark/verification harness missing on disk: {b}")
        elif b not in cmake:
            errors.append(f"[PROOFS] Mandatory benchmark harness not registered in CMakeLists.txt: {b}")

    types_blood = ROOT / "examples/blood_showcase/src/types.blood"
    if not types_blood.is_file():
        errors.append("[SHOWCASE] Missing examples/blood_showcase/src/types.blood.")
    else:
        tb = types_blood.read_text(encoding="utf-8")
        m = re.search(r"SCENE_COUNT\s*:\s*u32\s*=\s*(\d+)u32", tb)
        if not m or int(m.group(1)) < EXPECTED_BLOOD_SCENE_COUNT:
            got = m.group(1) if m else "missing"
            errors.append(
                f"[SHOWCASE] Blood showcase SCENE_COUNT is {got}, expected >= {EXPECTED_BLOOD_SCENE_COUNT}."
            )

    run_sh = ROOT / "examples/blood_showcase/run.sh"
    if not run_sh.is_file():
        errors.append("[SHOWCASE] Missing examples/blood_showcase/run.sh.")
    elif not os.access(run_sh, os.X_OK):
        errors.append("[SHOWCASE] examples/blood_showcase/run.sh must remain executable.")

    summary = (
        f"proofs: {len(MANDATORY_PROOF_TESTS)} proof suites, {len(MANDATORY_BENCHMARKS)} harnesses, "
        f"{EXPECTED_BLOOD_SCENE_COUNT}-scene Blood showcase inventory verified"
    )
    return errors, summary


def check_swift_skills() -> tuple[list[str], str]:
    errors: list[str] = []

    # 1. All 8 Swift 6 + Metal 4+ exemplars present and registered
    reg_path = ROOT / "swift/Sources/BoilExemplars/BoilExemplarRegistry.swift"
    reg_txt = reg_path.read_text(encoding="utf-8") if reg_path.is_file() else ""
    if not reg_path.is_file():
        errors.append("[SWIFT] Missing swift/Sources/BoilExemplars/BoilExemplarRegistry.swift.")
    for case_name, rel_path in MANDATORY_SWIFT_EXEMPLARS:
        p = ROOT / rel_path
        if not p.is_file():
            errors.append(f"[SWIFT] Missing mandatory exemplar: {rel_path}")
        if reg_txt and f".{case_name}" not in reg_txt:
            errors.append(f"[SWIFT] Exemplar case '.{case_name}' not registered in BoilExemplarRegistry.swift.")

    # 2. Metal 4+ device guard, @available(macOS 26.0, iOS 26.0, *) gating, Option B interop/clock/interpolator files, showcase app & Swift Testing suite
    ctx_path = ROOT / "swift/Sources/BoilMetal4/Metal4DeviceContext.swift"
    if not ctx_path.is_file() or "supportsFamily(.metal4)" not in ctx_path.read_text(encoding="utf-8"):
        errors.append("[METAL4] Metal4DeviceContext.swift must verify device.supportsFamily(.metal4).")
    for mtl4_rel in [
        "swift/Sources/BoilMetal4/Metal4DeviceContext.swift",
        "swift/Sources/BoilMetal4/Metal4SceneRenderer.swift",
    ]:
        mtl4_path = ROOT / mtl4_rel
        if not mtl4_path.is_file() or "@available(macOS 26.0, iOS 26.0, *)" not in mtl4_path.read_text(encoding="utf-8"):
            errors.append(
                f"[METAL4] {mtl4_rel} must gate pure Metal 4+ types with @available(macOS 26.0, iOS 26.0, *)."
            )

    for opt_b_rel in [
        "swift/Sources/BoilMetal4/FixedTimestepClock.swift",
        "swift/Sources/BoilMetal4/PoseInterpolator.swift",
        "swift/Sources/BoilMetal4/Metal4GpuInterop.swift",
    ]:
        if not (ROOT / opt_b_rel).is_file():
            errors.append(f"[METAL4] Missing required Option B Metal 4 file: {opt_b_rel}")

    for app_rel in [
        "swift/Sources/BoilShowcaseApp/main.swift",
        "swift/Sources/BoilShowcaseApp/ShowcaseViewModel.swift",
        "swift/Sources/BoilShowcaseApp/Metal4ViewportView.swift",
        "swift/Sources/BoilShowcaseApp/ShowcaseContentView.swift",
    ]:
        if not (ROOT / app_rel).is_file():
            errors.append(f"[SWIFT] Missing BoilShowcaseApp file: {app_rel}")
    vm_path = ROOT / "swift/Sources/BoilShowcaseApp/ShowcaseViewModel.swift"
    if vm_path.is_file():
        vm_code = "\n".join(
            strip_line_comment(ln) for ln in strip_block_comments(vm_path.read_text(encoding="utf-8")).splitlines()
        )
        for req_tok in ("FixedTimestepClock", "PoseInterpolator", "Metal4DeviceContext(world:"):
            if req_tok not in vm_code:
                errors.append(
                    f"[SWIFT] ShowcaseViewModel.swift must use '{req_tok}' for Option B Metal 4 pacing/interop."
                )
    main_swift = ROOT / "swift/Sources/BoilShowcaseApp/main.swift"
    if main_swift.is_file() and "--headless" not in main_swift.read_text(encoding="utf-8"):
        errors.append("[SWIFT] BoilShowcaseApp/main.swift must support --headless verification mode.")

    verify_sh = ROOT / "tools/verify_local.sh"
    if not verify_sh.is_file():
        errors.append("[VERIFY] Missing tools/verify_local.sh.")
    elif not os.access(verify_sh, os.X_OK):
        errors.append("[VERIFY] tools/verify_local.sh must remain executable.")

    cmake_path = ROOT / "CMakeLists.txt"
    if not cmake_path.is_file():
        errors.append("[CMAKE] Missing root CMakeLists.txt.")
    else:
        cmake_txt = cmake_path.read_text(encoding="utf-8")
        arc_block = re.search(
            r'set_source_files_properties\s*\(([^)]*src/L1_substrate/metal_runtime_interop\.mm[^)]*'
            r'PROPERTIES\s+COMPILE_OPTIONS\s+"-fobjc-arc"[^)]*)\)',
            cmake_txt,
            flags=re.S,
        )
        if not arc_block:
            errors.append(
                '[CMAKE] src/L1_substrate/metal_runtime_interop.mm must be registered with '
                'COMPILE_OPTIONS "-fobjc-arc" via set_source_files_properties in CMakeLists.txt.'
            )

    for test_rel in [
        "swift/Tests/BoilTests/BoilWrapperTests.swift",
        "swift/Tests/BoilTests/BoilExemplarsAndMetal4Tests.swift",
    ]:
        tp = ROOT / test_rel
        if not tp.is_file():
            errors.append(f"[SWIFT] Missing Swift test file: {test_rel}")
        elif "@Test(" not in tp.read_text(encoding="utf-8"):
            errors.append(f"[SWIFT] Swift test file contains no @Test cases: {test_rel}")

    # 3. Progressive-disclosure skills/boil/ hub, references, and recipes
    skill_hub = ROOT / "skills/boil/SKILL.md"
    if not skill_hub.is_file():
        errors.append("[SKILLS] Missing skills/boil/SKILL.md.")
    else:
        hub_txt = skill_hub.read_text(encoding="utf-8")
        hub_lines = hub_txt.splitlines()
        if not (hub_txt.startswith("---\n") and "name: boil" in "\n".join(hub_lines[:10])):
            errors.append("[SKILLS] skills/boil/SKILL.md missing YAML frontmatter with 'name: boil'.")
        if len(hub_lines) > MAX_SKILL_HUB_LOC:
            errors.append(
                f"[SKILLS] skills/boil/SKILL.md has {len(hub_lines)} LOC (max {MAX_SKILL_HUB_LOC} for progressive disclosure)."
            )
        if "No upfront dump" not in hub_txt:
            errors.append("[SKILLS] skills/boil/SKILL.md must state the progressive-disclosure 'No upfront dump' rule.")

    for ref_rel in MANDATORY_SKILL_REFERENCES:
        if not (ROOT / ref_rel).is_file():
            errors.append(f"[SKILLS] Missing reference doc: {ref_rel}")
    for ex_rel in MANDATORY_SKILL_EXAMPLES:
        if not (ROOT / ex_rel).is_file():
            errors.append(f"[SKILLS] Missing skill example recipe: {ex_rel}")

    # 4. Root AGENTS.md hygiene (no legacy Jolt instructions; routes to skills/boil/SKILL.md)
    agents_path = ROOT / "AGENTS.md"
    if not agents_path.is_file():
        errors.append("[SKILLS] Missing root AGENTS.md.")
    else:
        agents_txt = agents_path.read_text(encoding="utf-8")
        if "skills/boil/SKILL.md" not in agents_txt:
            errors.append("[SKILLS] Root AGENTS.md must link to skills/boil/SKILL.md.")
        for stale_tok in ["cmake_vs2026_cl.bat", "JoltPhysics.slnx", "PhysicsTestContext"]:
            if stale_tok in agents_txt:
                errors.append(f"[SKILLS] Root AGENTS.md still contains stale legacy Jolt token '{stale_tok}'.")

    # 5. Zero broken relative markdown links across AGENTS.md and skills/boil/**/*.md
    md_files = [p for p in [agents_path, skill_hub, *(ROOT / r for r in MANDATORY_SKILL_REFERENCES)] if p.is_file()]
    link_re = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
    links_checked = 0
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        in_fence = False
        for idx, line in enumerate(text.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in link_re.finditer(line):
                raw_target = m.group(1)
                if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_target = raw_target.split("#", 1)[0]
                if not rel_target:
                    continue
                links_checked += 1
                resolved = (md.parent / rel_target).resolve()
                if not resolved.exists():
                    errors.append(
                        f"[LINK] {md.relative_to(ROOT)}:{idx}: broken relative markdown link '{raw_target}'."
                    )

    summary = (
        f"swift_skills: {len(MANDATORY_SWIFT_EXEMPLARS)} exemplars, showcase app, "
        f"clock/interpolator/GPU interop wiring, verify_local.sh, BoilTests, "
        f"{len(MANDATORY_SKILL_REFERENCES)} references, {len(MANDATORY_SKILL_EXAMPLES)} recipes & "
        f"{links_checked} markdown links verified"
    )
    return errors, summary


SUITES = {
    "manifests": check_manifests,
    "abi": check_abi,
    "discipline": check_discipline,
    "proofs": check_proofs,
    "swift_skills": check_swift_skills,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Boil zero-build CI regression invariants.")
    parser.add_argument(
        "--suite",
        choices=["all", *SUITES.keys()],
        default="all",
        help="Which invariant suite to run (default: all).",
    )
    args = parser.parse_args()

    selected = list(SUITES.keys()) if args.suite == "all" else [args.suite]
    all_errors: list[str] = []

    for name in selected:
        errs, summary = SUITES[name]()
        if errs:
            print(f"FAIL  {summary}")
            for e in errs:
                print(f"  ERROR {e}")
            all_errors.extend(errs)
        else:
            print(f"PASS  {summary}")

    if all_errors:
        print(f"\nBoil Invariant Check FAILED with {len(all_errors)} violation(s).")
        return 1
    print(f"\nBoil Invariant Check PASSED ({len(selected)}/{len(selected)} suite(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

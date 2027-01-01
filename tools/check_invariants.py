#!/usr/bin/env python3
"""
Boil Zero-Build Regression Invariant Enforcer
---------------------------------------------
Codifies Boil's non-negotiable engineering invariants so CI catches regressions
in seconds without compiling C++, Metal, Swift, or Blood binaries.

Suites:
  - manifests  : Explicit CMake source/shader/test registration, compiler & determinism flags,
                 SwiftPM layout, zero tracked build artifacts, zero legacy Jolt/Vulkan remnants.
  - abi        : 100% C11 declaration <-> extern "C" implementation parity, pure C11 header
                 hygiene, modulemap export, Blood FFI & Swift binding sync.
  - discipline : Simulation determinism hygiene, zero exceptions/RTTI in src/, BodyStore SoA
                 column parity & bloat ceiling, ThermalGovernor battery/solver guards,
                 interstellar cell-size lock, Metal kernel liveness, SPDX headers.
  - proofs     : Presence & CMake registration of all mandatory proof/stress suites and all
                 19 Blood showcase scenes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MIN_C11_ABI_FUNCTIONS = 180
MIN_C11_ABI_VERSION = 2
MAX_BODYSTORE_DENSE_SOA_COLUMNS = 47
EXPECTED_BLOOD_SCENE_COUNT = 19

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

SPDX_DIRS = ["include/boil", "src", "shaders"]
SOURCE_EXTS = {".h", ".hpp", ".cpp", ".inl", ".mm", ".m", ".metal"}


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

    # 5. SwiftPM manifest consistency
    pkg_path = ROOT / "Package.swift"
    if not pkg_path.is_file():
        errors.append("[MANIFEST] Missing Package.swift.")
    else:
        pkg = pkg_path.read_text(encoding="utf-8")
        for tok in ['path: "dist/Boil.xcframework"', 'path: "swift/Sources/Boil"', '.linkedFramework("Metal")']:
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
    c_hdr_path = ROOT / "include/boil/boil_c.h"
    if not c_hdr_path.is_file():
        return (["[ABI] Missing include/boil/boil_c.h."], "abi")
    c_hdr_raw = c_hdr_path.read_text(encoding="utf-8")
    c_hdr = strip_block_comments(c_hdr_raw)

    # 1. Include guard, ABI version, extern "C" guards
    if "#ifndef BOIL_C_API_H" not in c_hdr or "#define BOIL_C_API_H" not in c_hdr:
        errors.append("[ABI] include/boil/boil_c.h missing BOIL_C_API_H include guard.")
    if 'extern "C"' not in c_hdr or c_hdr.count("#ifdef __cplusplus") < 2:
        errors.append('[ABI] include/boil/boil_c.h missing balanced #ifdef __cplusplus / extern "C" guards.')

    ver_m = re.search(r"#define\s+BOIL_C_ABI_VERSION\s+(\d+)u?\b", c_hdr)
    abi_ver = int(ver_m.group(1)) if ver_m else 0
    if abi_ver < MIN_C11_ABI_VERSION:
        errors.append(f"[ABI] BOIL_C_ABI_VERSION is {abi_ver}, expected >= {MIN_C11_ABI_VERSION}.")

    # 2. Pure C11 check (no C++ keywords outside #ifdef __cplusplus)
    cpp_re = re.compile(r"\b(?:namespace|class|template|nullptr|constexpr|typename|static_cast|reinterpret_cast)\b|::")
    in_cpp_guard = False
    for idx, line in enumerate(c_hdr.splitlines(), start=1):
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
                errors.append(f"[ABI] include/boil/boil_c.h:{idx}: C++ construct '{m.group(0)}' outside #ifdef __cplusplus.")

    # 3. 100% C11 declaration <-> implementation parity
    decls = sorted(set(re.findall(r"\b(boil_[a-z0-9_]+)\s*\(", c_hdr)))
    if len(decls) < MIN_C11_ABI_FUNCTIONS:
        errors.append(
            f"[ABI] C11 ABI surface shrank to {len(decls)} functions (minimum expected: {MIN_C11_ABI_FUNCTIONS})."
        )

    defs: dict[str, list[str]] = {}
    def_re = re.compile(r"(?m)^[A-Za-z_][\w\s\*]*\b(boil_[a-z0-9_]+)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{")
    for cpp in sorted((ROOT / "src/L7_api").glob("boil_c_api*.cpp")):
        text = strip_block_comments(cpp.read_text(encoding="utf-8"))
        for m in def_re.finditer(text):
            defs.setdefault(m.group(1), []).append(cpp.name)

    decl_set, def_set = set(decls), set(defs)
    for missing in sorted(decl_set - def_set):
        errors.append(f"[ABI] Declared in boil_c.h but missing implementation in src/L7_api/boil_c_api*.cpp: {missing}")
    for orphan in sorted(def_set - decl_set):
        errors.append(f"[ABI] Defined in src/L7_api/boil_c_api*.cpp but not declared in boil_c.h: {orphan}")
    for fn, files in sorted(defs.items()):
        if len(files) > 1:
            errors.append(f"[ABI] Duplicate C11 ABI definition for '{fn}' across: {', '.join(files)}")

    # 4. Modulemap check
    mm_path = ROOT / "include/boil/module.modulemap"
    if not mm_path.is_file():
        errors.append("[ABI] Missing include/boil/module.modulemap.")
    else:
        mm = mm_path.read_text(encoding="utf-8")
        if "module BoilC" not in mm or '"boil_c.h"' not in mm:
            errors.append('[ABI] include/boil/module.modulemap must define module BoilC exporting "boil_c.h".')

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
            errors.append(f"[FFI] Blood FFI binds '{missing}' which is missing from include/boil/boil_c.h.")
        bver_m = re.search(r"BOIL_C_ABI_VERSION\s*:\s*u32\s*=\s*(\d+)u32", ffi)
        if not bver_m or int(bver_m.group(1)) != abi_ver:
            errors.append(
                f"[FFI] BOIL_C_ABI_VERSION mismatch between boil_c.h ({abi_ver}) and boil_ffi.blood."
            )

    # 6. Swift wrapper parity
    swift_path = ROOT / "swift/Sources/Boil/Boil.swift"
    swift_syms: list[str] = []
    if not swift_path.is_file():
        errors.append("[FFI] Missing swift/Sources/Boil/Boil.swift.")
    else:
        swift_txt = swift_path.read_text(encoding="utf-8")
        swift_syms = sorted(set(re.findall(r"\b(boil_[a-z0-9_]+)\s*\(", swift_txt)))
        for missing in sorted(set(swift_syms) - decl_set):
            errors.append(f"[FFI] Swift wrapper calls '{missing}' which is missing from include/boil/boil_c.h.")

    summary = (
        f"abi: {len(decls)}/{len(defs)} C11 ABI v{abi_ver} symbols matched, "
        f"{len(blood_syms)} Blood FFI & {len(swift_syms)} Swift bindings verified"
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

    # 7. SPDX license header discipline on all Boil library/shader files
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
        f"battery/solver gates, {len(kernels)} Metal kernels, {spdx_checked} SPDX headers verified"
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


SUITES = {
    "manifests": check_manifests,
    "abi": check_abi,
    "discipline": check_discipline,
    "proofs": check_proofs,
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

#!/usr/bin/env python3
"""
Boil Architecture Enforcer
--------------------------
Mechanically validates:
  1. Hard <= 1,000 LOC cap on every Boil source/header/shader file.
  2. Strict 7-layer acyclic include DAG (zero upward edges, zero L5A/L5B sibling cross-edges, zero cycles).
  3. Hermetic public headers under include/boil/ (no NEON/Metal/ObjC/src internal leaks).
  4. Apple Silicon exclusive codebase (zero legacy x86/SSE/AVX/VSX/RVV/Win/Linux/Android/WASM/DX12/VK/WGPU tokens).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAX_LOC = 1000
WARN_LOC = 800

CHECKED_DIRS = ["include/boil", "src", "shaders"]
SOURCE_EXTS = {".h", ".hpp", ".cpp", ".inl", ".mm", ".m", ".metal"}

# Strict layer hierarchy: higher layers may ONLY include strictly lower layers (or same-module files).
LAYER_RANK = {
    "L0_core": 0,
    "L1_substrate": 1,
    "L2_geometry": 2,
    "L3_matter": 3,
    "L4_spatial": 4,
    "L5_domains": 5,
    "L5_actors": 6,
    "L6_world": 7,
    "L7_api": 8,
    "public": 9,  # Public headers define contracts; internal L0-L6 may include ONLY L0-level public value types if placed in boil/types.hpp
}

# Public headers allowed to be included by lower layers (pure value types / IDs / version / platform).
PUBLIC_CORE_HEADERS = {
    "boil/platform.hpp",
    "boil/types.hpp",
    "boil/version.hpp",
    "boil/handles.hpp",
    "boil/units.hpp",
    "boil/result.hpp",
    "boil/desc.hpp",
}

FORBIDDEN_PLATFORM_PATTERNS = [
    r"\bJPH_USE_SSE\b",
    r"\bJPH_USE_SSE4_1\b",
    r"\bJPH_USE_SSE4_2\b",
    r"\bJPH_USE_AVX\b",
    r"\bJPH_USE_AVX2\b",
    r"\bJPH_USE_AVX512\b",
    r"\bJPH_USE_VSX\b",
    r"\bJPH_USE_RVV\b",
    r"\bJPH_USE_DX12\b",
    r"\bJPH_USE_VK\b",
    r"\bJPH_USE_WGPU\b",
    r"\bJPH_PLATFORM_WINDOWS\b",
    r"\bJPH_PLATFORM_LINUX\b",
    r"\bJPH_PLATFORM_ANDROID\b",
    r"\bJPH_PLATFORM_WASM\b",
    r"\bJPH_PLATFORM_BLUE\b",
    r"\b_WIN32\b",
    r"\b__x86_64__\b",
    r"\b__SSE2__\b",
    r"\b__AVX2__\b",
]
FORBIDDEN_PLATFORM_RE = re.compile("|".join(FORBIDDEN_PLATFORM_PATTERNS))

FORBIDDEN_PUBLIC_HEADER_PATTERNS = [
    r'#\s*include\s*[<"]arm_neon\.h[>"]',
    r'#\s*include\s*[<"]arm_sme\.h[>"]',
    r'#\s*include\s*[<"]Metal/',
    r'#\s*include\s*[<"]Foundation/',
    r'#\s*import\s+',
    r'@interface\b',
    r'@protocol\b',
    r'#\s*include\s*"L[0-7]_',
]
FORBIDDEN_PUBLIC_RE = re.compile("|".join(FORBIDDEN_PUBLIC_HEADER_PATTERNS))

INCLUDE_RE = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^>"]+)[>"]')


def classify_file(rel_path: Path) -> tuple[str, str | None, int]:
    """Return (layer_name, sub_domain_or_none, rank)."""
    parts = rel_path.parts
    if parts[0] == "include" and len(parts) >= 2 and parts[1] == "boil":
        header_key = "/".join(parts[1:])
        if header_key in PUBLIC_CORE_HEADERS:
            return ("public_core", None, 0)
        return ("public", None, LAYER_RANK["public"])
    if parts[0] == "shaders":
        # Shaders sit at L1/L5 compute boundary; must not include C++ src headers except shared ABI headers
        return ("shaders", parts[1] if len(parts) > 2 else None, 5)
    if parts[0] == "src" and len(parts) >= 2:
        layer = parts[1]
        if layer not in LAYER_RANK:
            return (f"unknown:{layer}", None, 99)
        subdomain = parts[2] if len(parts) >= 4 else None
        return (layer, subdomain, LAYER_RANK[layer])
    return ("other", None, 99)


def resolve_include(src_file: Path, inc_path: str, is_angle: bool) -> Path | None:
    """Resolve an include path to a repo-relative Path if it belongs to Boil."""
    candidates: list[Path] = []
    if not is_angle:
        candidates.append((src_file.parent / inc_path).resolve())
    candidates.append((ROOT / "include" / inc_path).resolve())
    candidates.append((ROOT / "src" / inc_path).resolve())
    candidates.append((ROOT / "shaders" / inc_path).resolve())
    for cand in candidates:
        if cand.is_file():
            try:
                return cand.relative_to(ROOT)
            except ValueError:
                return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Boil architectural invariants.")
    parser.add_argument(
        "--strict-no-legacy",
        action="store_true",
        help="Fail if legacy Jolt/ directory still exists.",
    )
    parser.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Treat soft-cap warnings (e.g. >800 LOC) as failures.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    if args.strict_no_legacy and (ROOT / "Jolt").exists():
        errors.append("[LEGACY] Legacy Jolt/ directory still exists under --strict-no-legacy.")

    boil_files: list[Path] = []
    for d in CHECKED_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_EXTS:
                boil_files.append(path.relative_to(ROOT))

    graph: dict[Path, set[Path]] = defaultdict(set)

    for rel in boil_files:
        abs_path = ROOT / rel
        text = abs_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        loc = len(lines)

        # 1. Hard LOC cap
        if loc > MAX_LOC:
            errors.append(f"[LOC] {rel}: {loc} lines exceeds hard cap of {MAX_LOC}.")
        elif loc > WARN_LOC:
            warnings.append(f"[LOC] {rel}: {loc} lines (approaching {MAX_LOC} cap).")

        # 2. Forbidden legacy platform tokens
        for idx, line in enumerate(lines, start=1):
            m = FORBIDDEN_PLATFORM_RE.search(line)
            if m:
                errors.append(f"[PLATFORM] {rel}:{idx}: forbidden legacy platform token '{m.group(0)}'.")

        src_layer, src_sub, src_rank = classify_file(rel)
        if src_layer.startswith("unknown:"):
            errors.append(f"[LAYOUT] {rel}: unrecognized layer directory '{src_layer}'.")

        # 3. Hermetic public headers
        if rel.parts[0] == "include":
            for idx, line in enumerate(lines, start=1):
                m = FORBIDDEN_PUBLIC_RE.search(line)
                if m:
                    errors.append(f"[HERMETIC] {rel}:{idx}: public header leaks internal/platform construct '{m.group(0)}'.")

        # 4. Include DAG checks
        for idx, line in enumerate(lines, start=1):
            m = INCLUDE_RE.match(line)
            if not m:
                continue
            delim, inc_path = m.group(1), m.group(2)
            target = resolve_include(abs_path, inc_path, is_angle=(delim == "<"))
            if target is None:
                # Check if accidentally including legacy Jolt/
                if inc_path.startswith("Jolt/"):
                    errors.append(f"[LEGACY_INC] {rel}:{idx}: Boil file must not include legacy '{inc_path}'.")
                continue

            graph[rel].add(target)
            dst_layer, dst_sub, dst_rank = classify_file(target)

            # Public headers may only include public headers
            if rel.parts[0] == "include" and target.parts[0] != "include":
                errors.append(f"[DAG] {rel}:{idx}: public header includes non-public '{target}'.")
                continue

            # Shaders may only include shaders or public core/abi headers
            if src_layer == "shaders":
                if target.parts[0] not in ("shaders", "include"):
                    errors.append(f"[DAG] {rel}:{idx}: shader includes non-shader/public '{target}'.")
                continue

            # L7_api is the implementation layer for public L7 facade headers (world.hpp, boil.hpp, boil_c.h)
            if src_layer == "L7_api" and dst_layer == "public":
                continue

            # Explicit L5_actors <-> L5_domains cross-edge prohibition
            if (src_layer == "L5_actors" and dst_layer == "L5_domains") or (
                src_layer == "L5_domains" and dst_layer == "L5_actors"
            ):
                errors.append(
                    f"[DAG] {rel}:{idx}: forbidden L5 cross-layer dependency {src_layer} -> {dst_layer} via '{target}'."
                )
                continue

            # Upward layer violation
            if dst_rank > src_rank:
                errors.append(
                    f"[DAG] {rel}:{idx}: upward dependency {src_layer}(L{src_rank}) -> {dst_layer}(L{dst_rank}) via '{target}'."
                )
                continue

            # Sibling cross-domain isolation in L5_domains and L5_actors
            if src_layer in ("L5_domains", "L5_actors") and dst_layer == src_layer:
                if src_sub is not None and dst_sub is not None and src_sub != dst_sub:
                    errors.append(
                        f"[DAG] {rel}:{idx}: forbidden sibling domain dependency {src_layer}/{src_sub} -> {dst_layer}/{dst_sub} via '{target}'."
                    )

    # 5. Cycle detection (DFS 3-color)
    color: dict[Path, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[Path] = []

    def dfs(node: Path) -> None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            c = color.get(nxt, 0)
            if c == 1:
                cycle_start = stack.index(nxt)
                cycle = " -> ".join(str(p) for p in stack[cycle_start:] + [nxt])
                errors.append(f"[CYCLE] Include cycle detected: {cycle}")
            elif c == 0:
                dfs(nxt)
        stack.pop()
        color[node] = 2

    for node in sorted(boil_files):
        if color.get(node, 0) == 0:
            dfs(node)

    print(f"Boil Architecture Check: scanned {len(boil_files)} files across {', '.join(CHECKED_DIRS)}")
    for w in warnings:
        print(f"  WARN  {w}")
    for e in errors:
        print(f"  ERROR {e}")

    if errors or (args.fail_on_warnings and warnings):
        print(f"FAILED with {len(errors)} architectural violation(s) and {len(warnings)} warning(s).")
        return 1
    print("PASSED: 0 LOC violations, 0 DAG/cycle violations, 0 public-header leaks, 0 legacy platform tokens.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

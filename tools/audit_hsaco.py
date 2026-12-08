#!/usr/bin/env python3
"""Static gfx1030 HSACO SCR=0 / VSpill=0 / SSpill=0 audit gate for HIP object files."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def audit_object(obj_path: Path, expected_count: int, rocm: Path, verbose: bool) -> int:
    objcopy = rocm / "lib/llvm/bin/llvm-objcopy"
    bundler = rocm / "lib/llvm/bin/clang-offload-bundler"
    readelf = rocm / "lib/llvm/bin/llvm-readelf"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fatbin = tmp / (obj_path.stem + ".fatbin")
        subprocess.run(
            [str(objcopy), "--dump-section", f".hip_fatbin={fatbin}", str(obj_path)],
            check=True,
        )
        fatbin_bytes = fatbin.read_bytes()
        magic = b"__CLANG_OFFLOAD_BUNDLE__"
        offsets = []
        pos = 0
        while True:
            idx = fatbin_bytes.find(magic, pos)
            if idx < 0:
                break
            offsets.append(idx)
            pos = idx + len(magic)
        if not offsets:
            sys.exit(f"[AUDIT FAIL] {obj_path}: no {magic.decode('ascii')} found in .hip_fatbin")

        notes_chunks = []
        for bi, start in enumerate(offsets):
            end = offsets[bi + 1] if (bi + 1) < len(offsets) else len(fatbin_bytes)
            bundle = tmp / f"{obj_path.stem}_b{bi}.fatbin"
            bundle.write_bytes(fatbin_bytes[start:end])

            listed = subprocess.run(
                [str(bundler), "-type=o", f"-input={bundle}", "-list"],
                check=True,
                text=True,
                capture_output=True,
            ).stdout.splitlines()
            has_gfx1030 = any(
                line.strip() in (
                    "hip-amdgcn-amd-amdhsa--gfx1030",
                    "hipv4-amdgcn-amd-amdhsa--gfx1030",
                )
                for line in listed
            )
            if not has_gfx1030:
                continue

            hsaco = tmp / f"{obj_path.stem}_b{bi}.hsaco"
            subprocess.run(
                [
                    str(bundler),
                    "-type=o",
                    "-bundle-align=4096",
                    "-targets=hipv4-amdgcn-amd-amdhsa--gfx1030",
                    f"-input={bundle}",
                    f"-output={hsaco}",
                    "-unbundle",
                ],
                check=True,
            )
            notes_chunks.append(
                subprocess.run(
                    [str(readelf), "--notes", str(hsaco)],
                    check=True,
                    text=True,
                    capture_output=True,
                ).stdout
            )
        notes = "\n".join(notes_chunks)

    kernels = []
    cur = {}
    for line in notes.splitlines():
        m = re.search(r"\.(\w+):\s+(.*)", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip()
        if k == "agpr_count":
            cur = {}
        if k in (
            "name",
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "group_segment_fixed_size",
        ):
            cur[k] = int(v) if v.isdigit() else v
        if k == "wavefront_size" and "name" in cur:
            kernels.append(cur)
            cur = {}

    if len(kernels) != expected_count:
        sys.exit(
            f"[AUDIT FAIL] {obj_path}: expected {expected_count} kernel(s), got {len(kernels)}"
        )

    bad = []
    for k in kernels:
        if verbose:
            print(
                f"[AUDIT] {obj_path.name} :: {k['name']}: "
                f"VGPR={k['vgpr_count']} SGPR={k['sgpr_count']} "
                f"LDS={k['group_segment_fixed_size']} "
                f"SCR={k['private_segment_fixed_size']} "
                f"VSpill={k['vgpr_spill_count']} SSpill={k['sgpr_spill_count']}"
            )
        if (
            k["private_segment_fixed_size"] != 0
            or k["vgpr_spill_count"] != 0
            or k["sgpr_spill_count"] != 0
        ):
            bad.append(k["name"])
    if bad:
        sys.exit(f"[AUDIT FAIL] {obj_path}: spills/scratch detected in: {bad}")

    print(
        f"[AUDIT PASS] {obj_path}: {len(kernels)}/{expected_count} kernel(s) SCR=0, VSpill=0, SSpill=0"
    )
    return len(kernels)


def parse_spec(raw: str) -> tuple[Path, int]:
    if ":" not in raw:
        raise ValueError(f"Expected <obj>:<count>, got {raw!r}")
    path_str, count_str = raw.rsplit(":", 1)
    return Path(path_str), int(count_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Static gfx1030 HSACO SCR=0 audit gate")
    parser.add_argument(
        "--rocm",
        default=os.environ.get("ROCM_PATH", "/opt/rocm"),
        help="Path to ROCm toolchain (default: $ROCM_PATH or /opt/rocm)",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Only print per-object summaries"
    )
    parser.add_argument(
        "specs",
        nargs="+",
        help="Either '<obj>:<count>' specs or legacy '<obj> <count>' pair",
    )
    args = parser.parse_args()

    rocm = Path(args.rocm)
    if len(args.specs) == 2 and ":" not in args.specs[0] and args.specs[1].isdigit():
        pairs = [(Path(args.specs[0]), int(args.specs[1]))]
    else:
        pairs = [parse_spec(s) for s in args.specs]

    total = 0
    for obj_path, expected in pairs:
        total += audit_object(obj_path, expected, rocm, verbose=not args.quiet)
    print(f"[AUDIT SUMMARY] PASS ({len(pairs)} object(s), {total} kernel(s) SCR=0, VSpill=0, SSpill=0)")


if __name__ == "__main__":
    main()

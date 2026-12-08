#!/usr/bin/env python3
"""Stage live model packs into `models/` via symlinks, extract standalone token_remap,
verify `.goss` containers with `bin/goss-verify`, and emit `models/ARTIFACTS.json`.

Strictly CPU-only and non-destructive: never copies or modifies files under
`--experiments-root` or `--downloads-root`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKERS_DIR = REPO_ROOT / "packers"
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import goss_pack as gp  # noqa: E402
import token_remap as tr_mod  # noqa: E402


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    rel_path: str
    kind: str
    src_root: str  # "experiments" | "downloads" | "derived"
    src_rel: str
    builds: Tuple[str, ...] = ()
    format_hint: str = ""
    notes: str = ""


ARTIFACT_SPECS: List[ArtifactSpec] = [
    # Trunks
    ArtifactSpec(
        artifact_id="daisyrose-w4h1024-p1g",
        rel_path="models/trunks/daisyrose-27b-w4h1024-p1g.goss",
        kind="trunk",
        src_root="experiments",
        src_rel="goss/models/daisyrose-27b-v0-w4head-h1024.goss",
        builds=("a4-dflash", "a4-mtp", "vnext", "minimal"),
        format_hint="goss-v2",
        notes="v0.5 GPTQ SymW4G256 trunk + W4_G256 H1024 output.weight (v2 splice via packers/splice_goss_head.py)",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-w4h1024-w8head-p1g",
        rel_path="models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss",
        kind="trunk",
        src_root="experiments",
        src_rel="goss/models/daisyrose-27b-rx6800.goss",
        builds=("oracle",),
        format_hint="goss-v1",
        notes="SymW4G256 trunk + W8_ROW output.weight (base for NL4 calibration)",
    ),
    ArtifactSpec(
        artifact_id="obit-mallard-w4h1024-p1g",
        rel_path="models/trunks/obit-mallard-1.0-27b-w4h1024-p1g.goss",
        kind="trunk",
        src_root="experiments",
        src_rel="goss2/results/m2/obit-mallard-1.0-27b-w4h1024-p1g.goss",
        builds=("mallard",),
        format_hint="goss-v1",
        notes="Obit-Mallard-1.0-27B SymW4G256 trunk + W4_G256 H1024 output.weight",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-nl4-i8-g256-p1g",
        rel_path="models/trunks/daisyrose-27b-nl4-i8-g256-p1g.goss",
        kind="trunk",
        src_root="experiments",
        src_rel="goss2/results/stage3b_20261129/daisyrose-27b-nl4-i8-g256.goss",
        builds=("nl4-precision",),
        format_hint="goss-v2",
        notes="64-layer GPTQ Nl4I8G256 v2 trunk (nosq 64/64, W8_ROW head)",
    ),
    # Sidecars
    ArtifactSpec(
        artifact_id="obit-mallard-w8mla",
        rel_path="models/sidecars/obit-mallard-1.0-27b-w8mla.g2ml",
        kind="mla_sidecar",
        src_root="experiments",
        src_rel="goss2/results/m2/obit-mallard-1.0-27b-w8mla.g2ml",
        builds=("mallard",),
        format_hint="g2ml-v1",
    ),
    ArtifactSpec(
        artifact_id="obit-mallard-w8o-sidecar",
        rel_path="models/sidecars/obit-mallard-1.0-27b-w8o-sidecar.bin",
        kind="w8_gqa_sidecar",
        src_root="experiments",
        src_rel="goss2/results/m2/obit-mallard-1.0-27b-w8o-sidecar.bin",
        builds=("mallard",),
        format_hint="g2w8-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-vnext-mla",
        rel_path="models/sidecars/daisyrose-27b-vnext-mla.g2ml",
        kind="mla_sidecar",
        src_root="experiments",
        src_rel="goss2/results/daisy_vnext_r1/daisyrose-27b-vnext-mla.g2ml",
        builds=("vnext",),
        format_hint="g2ml-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-vnext-w8o-sidecar",
        rel_path="models/sidecars/daisyrose-27b-vnext-w8o-sidecar.bin",
        kind="w8_gqa_sidecar",
        src_root="experiments",
        src_rel="goss2/results/daisy_vnext_r1/daisyrose-27b-vnext-w8o-sidecar.bin",
        builds=("vnext",),
        format_hint="g2w8-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-w8-gqa-sidecar",
        rel_path="models/sidecars/daisyrose-27b-w8-gqa-sidecar.bin",
        kind="w8_gqa_sidecar",
        src_root="experiments",
        src_rel="goss2/results/stage3a_20261129/daisyrose_w8_gqa_sidecar.bin",
        builds=("nl4-precision", "oracle"),
        format_hint="g2w8-v1",
    ),
    # Drafters
    ArtifactSpec(
        artifact_id="dflash2-qwen38-27b-w4g256-p1g",
        rel_path="models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm",
        kind="drafter",
        src_root="experiments",
        src_rel="goss2/results/m1/dflash2-qwen38-27b-w4g256-p1g.g2dm",
        builds=("a4-dflash", "mallard"),
        format_hint="g2dm-v1",
    ),
    ArtifactSpec(
        artifact_id="dmtp-qwen38-27b-w4g256-p1g",
        rel_path="models/drafters/dmtp-qwen38-27b-w4g256-p1g.g2dm",
        kind="drafter",
        src_root="experiments",
        src_rel="goss2/results/m1/dmtp-qwen38-27b-w4g256-p1g.g2dm",
        builds=("vnext",),
        format_hint="g2dm-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-mall-dmtp",
        rel_path="models/drafters/daisyrose-27b-mall-dmtp.g2dm",
        kind="drafter",
        src_root="experiments",
        src_rel="goss2/results/daisy_vnext_r1/daisyrose-27b-mall-dmtp.g2dm",
        builds=("vnext",),
        format_hint="g2dm-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-native-mtp-nl4",
        rel_path="models/drafters/daisyrose-27b-mtp-nl4-i8-g256.g2mt",
        kind="drafter",
        src_root="experiments",
        src_rel="goss2/results/mtp_native/daisyrose-27b-mtp-nl4-i8-g256.g2mt",
        builds=("a4-mtp", "nl4-precision"),
        format_hint="g2mt-v1",
    ),
    ArtifactSpec(
        artifact_id="daisyrose-mall-drafter-d2048-v32k",
        rel_path="models/drafters/daisyrose-27b-mall-drafter-d2048-v32k.g2md",
        kind="drafter",
        src_root="experiments",
        src_rel="goss2/results/stage3d_20261129/daisyrose_mall_drafter_d2048_v32k.g2md",
        builds=("vnext",),
        format_hint="g2md-v1",
    ),
    # Tokenizers & Standalone token_remap
    ArtifactSpec(
        artifact_id="daisyrose-tokenizer",
        rel_path="models/tokenizers/daisyrose-27b-tokenizer.json",
        kind="tokenizer",
        src_root="downloads",
        src_rel="DaisyRose-27B-BF16/tokenizer.json",
        builds=("a4-dflash", "a4-mtp", "vnext", "oracle", "nl4-precision", "minimal"),
        format_hint="hf-tokenizer-json",
    ),
    ArtifactSpec(
        artifact_id="obit-mallard-tokenizer",
        rel_path="models/tokenizers/obit-mallard-1.0-27b-tokenizer.json",
        kind="tokenizer",
        src_root="experiments",
        src_rel="goss2/results/m2/tokenizer.json",
        builds=("mallard",),
        format_hint="hf-tokenizer-json",
    ),
    ArtifactSpec(
        artifact_id="p1g-eu-token-remap-135400",
        rel_path="models/tokenizers/p1g-eu-token-remap-135400.bin",
        kind="token_remap",
        src_root="derived",
        src_rel="models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss",
        builds=("a4-dflash", "a4-mtp", "mallard", "vnext", "oracle", "nl4-precision", "minimal"),
        format_hint="u32-le-135400",
        notes="Standalone P1G-EU uint32 token_remap[135400] decoupled from 14 GiB .goss files",
    ),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink() and link_path.resolve() == target_path.resolve():
            return
        link_path.unlink()
    os.symlink(str(target_path), str(link_path))


def _verify_goss_container(verify_bin: Path, goss_path: Path) -> dict:
    manifest_tmp = goss_path.parent / f".{goss_path.name}.verify.tmp.json"
    try:
        res = subprocess.run(
            [str(verify_bin), str(goss_path), "--emit-manifest", str(manifest_tmp)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"goss-verify failed on {goss_path} (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        return json.loads(manifest_tmp.read_text(encoding="utf-8"))
    finally:
        if manifest_tmp.exists():
            manifest_tmp.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage live model packs into models/ and generate ARTIFACTS.json.")
    ap.add_argument("--experiments-root", type=Path, required=True, help="Path to experiments/ directory")
    ap.add_argument("--downloads-root", type=Path, required=True, help="Path to downloads/ directory")
    ap.add_argument("--verify-bin", type=Path, default=REPO_ROOT / "bin/goss-verify", help="Path to goss-verify binary")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "models/ARTIFACTS.json", help="Output ARTIFACTS.json path")
    ap.add_argument("--workers", type=int, default=4, help="Parallel SHA-256 hashing threads")
    args = ap.parse_args(argv)

    exp_root = args.experiments_root.resolve()
    dl_root = args.downloads_root.resolve()
    verify_bin = args.verify_bin if args.verify_bin.is_absolute() else (REPO_ROOT / args.verify_bin)
    if not verify_bin.is_file():
        raise FileNotFoundError(f"goss-verify binary not found: {verify_bin} (run `make tools`)")

    present_paths: Dict[str, Path] = {}
    statuses: Dict[str, str] = {}

    for spec in ARTIFACT_SPECS:
        dst = REPO_ROOT / spec.rel_path
        if spec.src_root == "derived":
            continue
        base = exp_root if spec.src_root == "experiments" else dl_root
        src = base / spec.src_rel
        if dst.is_file() and not dst.is_symlink():
            present_paths[spec.artifact_id] = dst
            statuses[spec.artifact_id] = "present"
        elif src.is_file():
            _ensure_symlink(dst, src)
            present_paths[spec.artifact_id] = dst
            statuses[spec.artifact_id] = "present"
        else:
            if dst.is_symlink() and not dst.exists():
                dst.unlink()
            statuses[spec.artifact_id] = "pending_rebuild"

    # Extract standalone token_remap from staged base .goss (or experiments fallback)
    remap_spec = next(s for s in ARTIFACT_SPECS if s.artifact_id == "p1g-eu-token-remap-135400")
    remap_out = REPO_ROOT / remap_spec.rel_path
    remap_src = REPO_ROOT / remap_spec.src_rel
    if not remap_src.is_file():
        raise FileNotFoundError(f"Cannot extract standalone token_remap; missing {remap_src}")
    remap_arr = tr_mod.extract_from_goss(remap_src, expected_sha256=tr_mod.P1G_EU_REMAP_SHA256)
    remap_sha = tr_mod.write_token_remap(
        remap_arr, remap_out, orig_vocab=tr_mod.P1G_EU_ORIG_VOCAB_SIZE, expected_sha256=tr_mod.P1G_EU_REMAP_SHA256
    )
    assert remap_sha == tr_mod.P1G_EU_REMAP_SHA256
    present_paths[remap_spec.artifact_id] = remap_out
    statuses[remap_spec.artifact_id] = "present"

    # Hash all present artifacts in parallel
    hashes: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {aid: pool.submit(_sha256_file, p) for aid, p in present_paths.items()}
        for aid, fut in futs.items():
            hashes[aid] = fut.result()

    # Verify every present .goss trunk via bin/goss-verify
    goss_meta: Dict[str, dict] = {}
    for spec in ARTIFACT_SPECS:
        if spec.kind == "trunk" and statuses[spec.artifact_id] == "present":
            p = present_paths[spec.artifact_id]
            vm = _verify_goss_container(verify_bin, p)
            hdr, _specs, _rm = gp.parse_goss_container(p)
            goss_meta[spec.artifact_id] = {
                "format_version": int(vm["format_version"]),
                "trunk_encoding": vm["trunk_encoding"],
                "header_dir_sha256": vm["header_dir_sha256"],
                "tensor_count": int(vm["tensor_count"]),
                "vocab_size": int(vm["vocab_size"]),
                "n_layers": int(vm["n_layers"]),
                "d_model": int(vm["d_model"]),
                "d_ff": int(vm["d_ff"]),
                "head_tier": gp.TIER_NAMES.get(hdr["head_tier"], str(hdr["head_tier"])) if hdr["version"] >= 2 else None,
            }

    artifacts_out = []
    for spec in ARTIFACT_SPECS:
        st = statuses[spec.artifact_id]
        entry: dict = {
            "id": spec.artifact_id,
            "path": spec.rel_path,
            "kind": spec.kind,
            "status": st,
            "builds": list(spec.builds),
            "format": spec.format_hint,
        }
        if st == "present":
            p = present_paths[spec.artifact_id]
            entry["bytes"] = int(p.stat().st_size)
            entry["sha256"] = hashes[spec.artifact_id]
            if spec.artifact_id in goss_meta:
                entry["goss"] = goss_meta[spec.artifact_id]
        else:
            entry["bytes"] = None
            entry["sha256"] = None
            if spec.artifact_id == "daisyrose-nl4-i8-g256-p1g":
                entry["expected_file_bytes"] = 14457033216
                entry["expected_v1_header_dir_sha256"] = "b58eabdbe488139981b4569c746ebd5923077d9b978454ef6a2fb34976ddb244"
        if spec.notes:
            entry["notes"] = spec.notes
        artifacts_out.append(entry)

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "standalone_token_remap": {
            "path": remap_spec.rel_path,
            "vocab_size": int(remap_arr.size),
            "bytes": int(remap_out.stat().st_size),
            "sha256": remap_sha,
        },
        "artifacts": artifacts_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    present_cnt = sum(1 for a in artifacts_out if a["status"] == "present")
    pending_cnt = sum(1 for a in artifacts_out if a["status"] != "present")
    print(f"[stage_models] Wrote {args.out} ({present_cnt} present, {pending_cnt} pending_rebuild)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

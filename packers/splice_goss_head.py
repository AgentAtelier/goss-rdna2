#!/usr/bin/env python3
"""splice_goss_head.py — CPU-only streaming head-splice tool for .goss containers.

Combines the calibrated trunk tensors from `--trunk` with `output.weight` (data +
scales + tier/flags) from `--head`, emitting a `.goss` v2 container with explicit
`trunk_encoding`, `head_tier`, `head_flags`, `header_dir_sha256`, and optional
`payload_sha256`.

Strictly CPU-only and streaming (~8 MiB buffer, < 64 MiB peak RSS). Refuses to
splice if geometry, `token_remap`, non-head tensor specs, or `output_norm.weight`
bytes differ between `--trunk` and `--head`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import goss_pack as gp  # noqa: E402

GEOM_KEYS = (
    "d_model",
    "d_ff",
    "n_layers",
    "vocab_size",
    "orig_vocab_size",
    "h_block",
    "h_seed",
    "full_attn_interval",
    "ssm_d_state",
    "ssm_n_group",
    "ssm_dt_rank",
    "ssm_d_conv",
    "head_dim",
    "n_heads",
    "n_kv_heads",
    "flags",
)


def classify_trunk_nibbles(path: Path, specs: List[gp.TensorSpec]) -> Tuple[int, int, int]:
    """Classify 4-bit trunk encoding from the leading 4 KiB of the first blk.* W4_G256 tensor."""
    target = next(
        (sp for sp in specs if sp.name.startswith("blk.") and sp.tier == gp.TIER_W4_G256 and sp.data_bytes >= 256),
        None,
    )
    if target is None:
        raise ValueError(f"No blk.* W4_G256 tensor >= 256 B found in {path}")
    sample_n = min(4096, target.data_bytes)
    with open(path, "rb") as f:
        f.seek(target.data_offset)
        buf = f.read(sample_n)
    if len(buf) != sample_n:
        raise ValueError(f"Short read sampling {target.name} in {path}")

    arr = np.frombuffer(buf, dtype=np.uint8)
    lo = arr & 0x0F
    hi = (arr >> 4) & 0x0F
    cnt = np.bincount(np.concatenate([lo, hi]), minlength=16)
    nib8 = int(cnt[8])
    nib15 = int(cnt[15])
    min_mass = (2 * sample_n) // 32
    if (nib8 + nib15) < min_mass:
        raise ValueError(f"Ambiguous nibble histogram in {path}: nib8={nib8}, nib15={nib15}")
    if nib15 >= 2 * nib8:
        return gp.TRUNK_ENC_W4, nib8, nib15
    if nib8 >= 2 * nib15:
        return gp.TRUNK_ENC_NL4, nib8, nib15
    raise ValueError(f"Cannot classify trunk encoding in {path}: nib8={nib8}, nib15={nib15}")


def _read_tensor_raw(path: Path, sp: gp.TensorSpec) -> Tuple[bytes, bytes]:
    with open(path, "rb") as f:
        f.seek(sp.data_offset)
        d = f.read(sp.data_bytes)
        if len(d) != sp.data_bytes:
            raise ValueError(f"Short data read for {sp.name} in {path}")
        s = b""
        if sp.scale_bytes > 0:
            f.seek(sp.scale_offset)
            s = f.read(sp.scale_bytes)
            if len(s) != sp.scale_bytes:
                raise ValueError(f"Short scale read for {sp.name} in {path}")
    return d, s


def _copy_range(fd_src: int, src_off: int, fd_dst: int, dst_off: int, length: int, chunk_bytes: int = 8 << 20) -> None:
    done = 0
    while done < length:
        take = min(chunk_bytes, length - done)
        buf = os.pread(fd_src, take, src_off + done)
        if len(buf) != take:
            raise EOFError(f"Short pread at offset {src_off + done} (expected {take}, got {len(buf)})")
        gp.pwrite_all(fd_dst, buf, dst_off + done)
        done += take


def validate_splice_inputs(
    trunk_path: Path, head_path: Path
) -> Tuple[dict, List[gp.TensorSpec], np.ndarray, dict, List[gp.TensorSpec], np.ndarray, int, int, int]:
    """Validate compatibility of trunk and head .goss containers before splicing."""
    trunk_hdr, trunk_specs, trunk_remap = gp.parse_goss_container(trunk_path)
    head_hdr, head_specs, head_remap = gp.parse_goss_container(head_path)

    for k in GEOM_KEYS:
        if trunk_hdr[k] != head_hdr[k]:
            raise ValueError(f"Header mismatch on '{k}': trunk={trunk_hdr[k]} vs head={head_hdr[k]}")

    if not np.array_equal(trunk_remap, head_remap):
        raise ValueError("token_remap differs between --trunk and --head")

    if len(trunk_specs) != len(head_specs):
        raise ValueError(f"tensor_count mismatch: trunk={len(trunk_specs)} vs head={len(head_specs)}")

    has_output = False
    has_output_norm = False
    for ts, hs in zip(trunk_specs, head_specs):
        if ts.name != hs.name:
            raise ValueError(f"Tensor directory order mismatch: trunk={ts.name!r} vs head={hs.name!r}")
        if ts.rows != hs.rows or ts.cols != hs.cols:
            raise ValueError(
                f"Shape mismatch on {ts.name}: trunk=({ts.rows}, {ts.cols}) vs head=({hs.rows}, {hs.cols})"
            )
        if ts.name == "output.weight":
            has_output = True
            continue
        if ts.name == "output_norm.weight":
            has_output_norm = True
        if (ts.tier, ts.flags, ts.data_bytes, ts.scale_bytes) != (hs.tier, hs.flags, hs.data_bytes, hs.scale_bytes):
            raise ValueError(
                f"Non-head tensor spec mismatch on {ts.name}: "
                f"trunk={(ts.tier, ts.flags, ts.data_bytes, ts.scale_bytes)} vs "
                f"head={(hs.tier, hs.flags, hs.data_bytes, hs.scale_bytes)}"
            )

    if not has_output:
        raise ValueError("output.weight missing from containers")
    if not has_output_norm:
        raise ValueError("output_norm.weight missing from containers")

    t_norm = next(sp for sp in trunk_specs if sp.name == "output_norm.weight")
    h_norm = next(sp for sp in head_specs if sp.name == "output_norm.weight")
    if _read_tensor_raw(trunk_path, t_norm) != _read_tensor_raw(head_path, h_norm):
        raise ValueError("output_norm.weight differs between --trunk and --head (refusing unsafe splice)")

    trunk_enc, nib8, nib15 = classify_trunk_nibbles(trunk_path, trunk_specs)
    if trunk_hdr["version"] == gp.GOSS_VERSION_V2 and trunk_hdr["trunk_encoding"] != trunk_enc:
        raise ValueError(
            f"v2 trunk_encoding ({trunk_hdr['trunk_encoding']}) disagrees with nibble encoding ({trunk_enc})"
        )

    return trunk_hdr, trunk_specs, trunk_remap, head_hdr, head_specs, head_remap, trunk_enc, nib8, nib15


def splice_goss_head(
    trunk_path: Path,
    head_path: Path,
    out_path: Path,
    compute_payload_sha: bool = True,
    dry_run: bool = False,
) -> dict:
    """Create a .goss v2 container combining trunk tensors from `trunk_path` and output.weight from `head_path`."""
    t0 = time.monotonic()
    (
        trunk_hdr,
        trunk_specs,
        trunk_remap,
        _head_hdr,
        head_specs,
        _head_remap,
        trunk_enc,
        nib8,
        nib15,
    ) = validate_splice_inputs(trunk_path, head_path)

    head_by_name = {sp.name: sp for sp in head_specs}
    trunk_src_by_name = {sp.name: sp for sp in trunk_specs}
    out_specs: List[gp.TensorSpec] = []
    for ts in trunk_specs:
        if ts.name == "output.weight":
            hs = head_by_name["output.weight"]
            out_specs.append(
                replace(
                    ts,
                    tier=hs.tier,
                    flags=hs.flags,
                    data_bytes=hs.data_bytes,
                    scale_bytes=hs.scale_bytes,
                    data_offset=0,
                    scale_offset=0,
                )
            )
        else:
            out_specs.append(replace(ts, data_offset=0, scale_offset=0))

    dir_offset = gp.GOSS_HEADER_BYTES
    remap_offset = gp.align_up(dir_offset + len(out_specs) * gp.GOSS_DESC_BYTES, gp.GOSS_PAYLOAD_ALIGN)
    payload_offset = gp.align_up(remap_offset + trunk_hdr["vocab_size"] * 4, gp.GOSS_PAYLOAD_ALIGN)

    cur = payload_offset
    for sp in out_specs:
        expected_d = gp.expected_data_bytes(sp.tier, sp.rows, sp.cols)
        expected_s = gp.expected_scale_bytes(sp.tier, sp.rows, sp.cols)
        if sp.data_bytes != expected_d or sp.scale_bytes != expected_s:
            raise ValueError(
                f"Unexpected tensor byte size on {sp.name}: got ({sp.data_bytes}, {sp.scale_bytes}), "
                f"expected ({expected_d}, {expected_s})"
            )
        sp.data_offset = cur
        cur = gp.align_up(cur + sp.data_bytes, gp.GOSS_PAYLOAD_ALIGN)

    scale_region_offset = cur
    for sp in out_specs:
        if sp.scale_bytes > 0:
            sp.scale_offset = cur
            cur = gp.align_up(cur + sp.scale_bytes, gp.GOSS_PAYLOAD_ALIGN)
        else:
            sp.scale_offset = 0
    file_bytes = cur

    out_head = next(sp for sp in out_specs if sp.name == "output.weight")
    rope_dim = int(trunk_hdr["rope_dim"]) if trunk_hdr["rope_dim"] > 0 else 64
    rope_theta = float(trunk_hdr["rope_theta"]) if trunk_hdr["rope_theta"] > 0.0 else 10000000.0
    rms_norm_eps = float(trunk_hdr["rms_norm_eps"]) if trunk_hdr["rms_norm_eps"] > 0.0 else 1e-6

    layout = {
        "d_model": trunk_hdr["d_model"],
        "d_ff": trunk_hdr["d_ff"],
        "n_layers": trunk_hdr["n_layers"],
        "vocab_size": trunk_hdr["vocab_size"],
        "orig_vocab_size": trunk_hdr["orig_vocab_size"],
        "full_attn_interval": trunk_hdr["full_attn_interval"],
        "ssm_d_state": trunk_hdr["ssm_d_state"],
        "ssm_n_group": trunk_hdr["ssm_n_group"],
        "ssm_dt_rank": trunk_hdr["ssm_dt_rank"],
        "ssm_d_conv": trunk_hdr["ssm_d_conv"],
        "head_dim": trunk_hdr["head_dim"],
        "n_heads": trunk_hdr["n_heads"],
        "n_kv_heads": trunk_hdr["n_kv_heads"],
        "rope_dim": rope_dim,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "head_tier": out_head.tier,
        "head_flags": out_head.flags,
        "dir_offset": dir_offset,
        "remap_offset": remap_offset,
        "payload_offset": payload_offset,
        "scale_region_offset": scale_region_offset,
        "file_bytes": file_bytes,
    }

    if dry_run:
        return {
            "dry_run": True,
            "trunk_encoding": trunk_enc,
            "nib8": nib8,
            "nib15": nib15,
            "head_tier": out_head.tier,
            "head_flags": out_head.flags,
            "file_bytes": file_bytes,
            "payload_offset": payload_offset,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    hdr_bytes, dir_bytes, remap_bytes, digest = gp.serialize_header_and_dir(
        out_specs,
        layout,
        trunk_remap,
        trunk_hdr["h_block"],
        trunk_hdr["h_seed"],
        format_version=gp.GOSS_VERSION_V2,
        trunk_encoding=trunk_enc,
        payload_sha256=b"\x00" * 32,
    )

    fd_trunk = os.open(str(trunk_path), os.O_RDONLY)
    fd_head = os.open(str(head_path), os.O_RDONLY)
    fd_out = os.open(str(tmp_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd_out, file_bytes)
        gp.pwrite_all(fd_out, hdr_bytes, 0)
        gp.pwrite_all(fd_out, dir_bytes, dir_offset)
        gp.pwrite_all(fd_out, remap_bytes, remap_offset)

        for dst_sp in out_specs:
            if dst_sp.name == "output.weight":
                src_fd = fd_head
                src_sp = head_by_name["output.weight"]
            else:
                src_fd = fd_trunk
                src_sp = trunk_src_by_name[dst_sp.name]

            _copy_range(src_fd, src_sp.data_offset, fd_out, dst_sp.data_offset, dst_sp.data_bytes)
            if dst_sp.scale_bytes > 0:
                _copy_range(src_fd, src_sp.scale_offset, fd_out, dst_sp.scale_offset, dst_sp.scale_bytes)

        payload_sha = b"\x00" * 32
        if compute_payload_sha:
            payload_sha = gp.hash_fd_range(fd_out, payload_offset, file_bytes - payload_offset)
            hdr_bytes, _dir_b, _remap_b, digest = gp.serialize_header_and_dir(
                out_specs,
                layout,
                trunk_remap,
                trunk_hdr["h_block"],
                trunk_hdr["h_seed"],
                format_version=gp.GOSS_VERSION_V2,
                trunk_encoding=trunk_enc,
                payload_sha256=payload_sha,
            )
            gp.pwrite_all(fd_out, hdr_bytes, 0)

        os.fsync(fd_out)
    except Exception:
        os.close(fd_out)
        fd_out = -1
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        os.close(fd_trunk)
        os.close(fd_head)
        if fd_out >= 0:
            os.close(fd_out)

    os.replace(tmp_path, out_path)
    elapsed_s = time.monotonic() - t0
    return {
        "dry_run": False,
        "out": str(out_path),
        "trunk_encoding": trunk_enc,
        "nib8": nib8,
        "nib15": nib15,
        "head_tier": out_head.tier,
        "head_flags": out_head.flags,
        "file_bytes": file_bytes,
        "payload_offset": payload_offset,
        "header_dir_sha256": digest.hex(),
        "payload_sha256": payload_sha.hex(),
        "elapsed_s": elapsed_s,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU-only streaming .goss head-splice tool (-> .goss v2)")
    ap.add_argument("--trunk", type=Path, required=True, help="Source .goss container providing trunk tensors")
    ap.add_argument("--head", type=Path, required=True, help="Source .goss container providing output.weight")
    ap.add_argument("--out", type=Path, required=True, help="Destination .goss v2 path")
    ap.add_argument("--no-payload-sha", action="store_true", help="Leave payload_sha256 zeroed")
    ap.add_argument("--dry-run", action="store_true", help="Validate compatibility and print layout without writing")
    args = ap.parse_args(argv)

    res = splice_goss_head(
        args.trunk,
        args.head,
        args.out,
        compute_payload_sha=not args.no_payload_sha,
        dry_run=args.dry_run,
    )
    print(
        f"[SPLICE {'DRY-RUN' if res['dry_run'] else 'DONE'}] "
        f"trunk_enc={res['trunk_encoding']} (nib8={res['nib8']}, nib15={res['nib15']}) "
        f"head_tier={gp.TIER_NAMES.get(res['head_tier'], res['head_tier'])} "
        f"head_flags=0x{res['head_flags']:x} file_bytes={res['file_bytes']:,}"
    )
    if not res["dry_run"]:
        print(
            f"  out={res['out']} elapsed={res['elapsed_s']:.2f}s "
            f"header_dir_sha256={res['header_dir_sha256']} payload_sha256={res['payload_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

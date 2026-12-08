#!/usr/bin/env python3
"""Pack H_1024-rotated W8_ROW GQA sidecar (attn_k, attn_v, attn_output) from BF16 safetensors.

Pure NumPy, CPU-only, zero GPU access.

Layout per GQA layer g in [0..15] (physical layers 3, 7, ..., 63), all 256-B aligned:
  [0]        attn_k W8  [1024, 5120] int8   (5,242,880 B)
  [+align]   attn_k D_w [1024]       f32    (    4,096 B)
  [+align]   attn_v W8  [1024, 5120] int8   (5,242,880 B)
  [+align]   attn_v D_w [1024]       f32    (    4,096 B)
  [+align]   attn_o W8  [5120, 6144] int8   (31,457,280 B)
  [+align]   attn_o D_w [5120]       f32    (   20,480 B)
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from pathlib import Path

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HSA_OVERRIDE_GFX_VERSION"] = ""

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import goss_pack as gp  # noqa: E402

MAGIC = 0x38573247  # 'G2W8'
VERSION = 1


def align256(n: int) -> int:
    return (n + 255) & ~255


def quantize_w8_row_h1024(w_f32: np.ndarray, h_seed: int = gp.GOSS_DEFAULT_H_SEED) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply sign+H_1024 along cols and quantize to W8_ROW; returns (q_i8, d_f32, sqnr_db)."""
    w_rot = np.ascontiguousarray(w_f32, dtype=np.float32).copy()
    signs = gp.goss_sign_vec(w_rot.shape[1], h_seed)
    w_rot *= signs[None, :]
    gp.fwht_block_inplace(w_rot, gp.GOSS_DEFAULT_H_BLOCK)

    q_i8, scale = gp.quantize_w8_row_chunk(w_rot)
    w_hat = q_i8.astype(np.float32) * scale[:, None]
    sig = float(np.sum(w_rot.astype(np.float64) ** 2))
    err = float(np.sum((w_rot.astype(np.float64) - w_hat.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig / max(err, 1e-30)) if sig > 0.0 else 99.0
    return np.ascontiguousarray(q_i8, dtype=np.int8), np.ascontiguousarray(scale, dtype="<f4"), sqnr


def pack_w8_gqa_sidecar(src_dir: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pool = gp.ShardPool(src_dir)
    try:
        k_w_bytes = 1024 * 5120
        k_d_bytes = 1024 * 4
        v_w_bytes = 1024 * 5120
        v_d_bytes = 1024 * 4
        o_w_bytes = 5120 * 6144
        o_d_bytes = 5120 * 4

        off_k_w = 0
        off_k_d = align256(off_k_w + k_w_bytes)
        off_v_w = align256(off_k_d + k_d_bytes)
        off_v_d = align256(off_v_w + v_w_bytes)
        off_o_w = align256(off_v_d + v_d_bytes)
        off_o_d = align256(off_o_w + o_w_bytes)
        block_bytes = align256(off_o_d + o_d_bytes)

        header = struct.pack(
            "<16I",
            MAGIC, VERSION, 16, 0,
            block_bytes, off_k_w, off_k_d, off_v_w,
            off_v_d, off_o_w, off_o_d, 1024,
            5120, 5120, 6144, 0,
        )
        assert len(header) == 64
        header_padded = header + b"\x00" * (256 - len(header))

        gqa_layers = [4 * g + 3 for g in range(16)]
        sqnrs = {"k": [], "v": [], "o": []}
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            f.write(header_padded)
            for g, il in enumerate(gqa_layers):
                buf = bytearray(block_bytes)
                specs = [
                    ("k", f"model.language_model.layers.{il}.self_attn.k_proj.weight", (1024, 5120), off_k_w, off_k_d),
                    ("v", f"model.language_model.layers.{il}.self_attn.v_proj.weight", (1024, 5120), off_v_w, off_v_d),
                    ("o", f"model.language_model.layers.{il}.self_attn.o_proj.weight", (5120, 6144), off_o_w, off_o_d),
                ]
                for tag, key, exp_shape, ow, od in specs:
                    w = pool.read_tensor_f32(key)
                    if tuple(w.shape) != exp_shape:
                        raise ValueError(f"{key}: expected {exp_shape}, got {tuple(w.shape)}")
                    q_i8, d_f32, sqnr = quantize_w8_row_h1024(w, h_seed=gp.GOSS_DEFAULT_H_SEED)
                    sqnrs[tag].append(sqnr)
                    qb = q_i8.tobytes()
                    db = d_f32.tobytes()
                    buf[ow : ow + len(qb)] = qb
                    buf[od : od + len(db)] = db
                f.write(buf)
                print(
                    f"  GQA {g:2d} (L{il:02d}): SQNR k={sqnrs['k'][-1]:.2f} dB | "
                    f"v={sqnrs['v'][-1]:.2f} dB | o={sqnrs['o'][-1]:.2f} dB",
                    flush=True,
                )

        os.replace(tmp_path, out_path)
        dt = time.perf_counter() - t0
        print(
            f"\n[PASS] Wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB, "
            f"block={block_bytes / (1024*1024):.3f} MiB) in {dt:.1f} s | "
            f"min SQNR: k={min(sqnrs['k']):.2f} v={min(sqnrs['v']):.2f} o={min(sqnrs['o']):.2f} dB"
        )
    finally:
        pool.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack W8_ROW GQA sidecar (pure NumPy, CPU-only).")
    ap.add_argument("--src", "--bf16-dir", dest="src", type=Path, required=True, help="BF16 safetensors directory")
    ap.add_argument("--out", "--output", dest="out", type=Path, required=True, help="Output sidecar .bin path")
    args = ap.parse_args(argv)
    pack_w8_gqa_sidecar(args.src, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

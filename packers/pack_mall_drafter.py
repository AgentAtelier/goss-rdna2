#!/usr/bin/env python3
"""Pack trained MALL-Resident Nano-EAGLE3 checkpoint + d2t_32768.bin into G2MD binary (CPU-only)."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Optional

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HSA_OVERRIDE_GFX_VERSION"] = ""

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import goss_pack as gp  # noqa: E402

MAGIC = 0x444D3247  # 'G2MD'
VERSION = 1


def align256(n: int) -> int:
    return (n + 255) & ~255


def pack_mall_drafter(ckpt_path: Path, d2t_path: Path, out_path: Path, meta_out: Optional[Path] = None) -> dict:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to load .pt checkpoints in pack_mall_drafter.py"
        ) from exc

    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    d2t = np.frombuffer(d2t_path.read_bytes(), dtype="<u4")
    assert d2t.shape == (32768,), f"Bad d2t shape {d2t.shape}"

    d_target = 5120
    d = 2048
    d_ff = 6144
    n_heads = 16
    n_kv_heads = 4
    vocab_k = 32768
    target_vocab = 135400

    t2d = np.full((target_vocab,), vocab_k, dtype="<u4")
    for s_idx, t_id in enumerate(d2t):
        t2d[int(t_id)] = s_idx

    def to_np(t) -> np.ndarray:
        return t.detach().to(torch.float32).contiguous().cpu().numpy()

    mat_specs = [
        ("lm_head",    to_np(sd["embed.weight"][:vocab_k])),
        ("fc_in",      to_np(sd["fc_in.weight"])),
        ("q_proj",     to_np(sd["layers.0.q_proj.weight"])),
        ("k_proj",     to_np(sd["layers.0.k_proj.weight"])),
        ("v_proj",     to_np(sd["layers.0.v_proj.weight"])),
        ("o_proj",     to_np(sd["layers.0.o_proj.weight"])),
        ("gate_proj",  to_np(sd["layers.0.gate_proj.weight"])),
        ("up_proj",    to_np(sd["layers.0.up_proj.weight"])),
        ("down_proj",  to_np(sd["layers.0.down_proj.weight"])),
        ("fc_fuse",    to_np(sd["fc_fuse.weight"])),
    ]
    vec_specs = [
        ("tap_norm0",  to_np(sd["tap_norm0.weight"])),
        ("tap_norm1",  to_np(sd["tap_norm1.weight"])),
        ("tap_norm2",  to_np(sd["tap_norm2.weight"])),
        ("norm1",      to_np(sd["layers.0.norm1.weight"])),
        ("norm2",      to_np(sd["layers.0.norm2.weight"])),
        ("out_norm",   to_np(sd["out_norm.weight"])),
        ("oov_embed",  to_np(sd["embed.weight"][vocab_k])),
    ]

    HEADER_BYTES = 256
    MAX_ENTRIES = 32
    ENTRY_BYTES = 64
    PAYLOAD_START = align256(HEADER_BYTES + MAX_ENTRIES * ENTRY_BYTES)

    entries = []
    payload_chunks: list[bytes] = []
    cur_off = PAYLOAD_START
    sqnr_report = {}
    mall_core_bytes = 0
    total_vram_bytes = 0

    def add_blob(name: str, kind: int, rows: int, cols: int, data: bytes, scale: bytes = b"") -> None:
        nonlocal cur_off
        d_off = cur_off
        pad_d = align256(len(data)) - len(data)
        payload_chunks.append(data + b"\x00" * pad_d)
        cur_off += len(data) + pad_d

        s_off = 0
        if scale:
            s_off = cur_off
            pad_s = align256(len(scale)) - len(scale)
            payload_chunks.append(scale + b"\x00" * pad_s)
            cur_off += len(scale) + pad_s

        entries.append((name, kind, rows, cols, d_off, len(data), s_off, len(scale)))

    for name, arr in mat_specs:
        pk_b, sc_b, sqnr = gp.quantize_pack_nl4_i8_g256_np(arr)
        m_dim, k_dim = arr.shape
        add_blob(name, 1, m_dim, k_dim, pk_b, sc_b)
        sqnr_report[name] = round(sqnr, 2)
        tot = align256(len(pk_b)) + align256(len(sc_b))
        total_vram_bytes += tot
        if name != "fc_fuse":
            mall_core_bytes += tot
        print(f"  packed {name:12s} [{m_dim:5d} x {k_dim:5d}] nl4_i8_g256: {tot / (1024**2):6.2f} MiB | SQNR={sqnr:.2f} dB", flush=True)

    for name, arr in vec_specs:
        fb = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        add_blob(name, 2, int(arr.size), 1, fb)
        total_vram_bytes += align256(len(fb))

    add_blob("d2t", 3, vocab_k, 1, d2t.tobytes())
    add_blob("t2d", 3, target_vocab, 1, t2d.tobytes())

    assert len(entries) <= MAX_ENTRIES
    hdr = struct.pack(
        "<16I",
        MAGIC, VERSION, d_target, d,
        d_ff, n_heads, n_kv_heads, vocab_k,
        target_vocab, len(entries), PAYLOAD_START, cur_off,
        mall_core_bytes, total_vram_bytes, 0, 0,
    )
    hdr_padded = hdr + b"\x00" * (HEADER_BYTES - len(hdr))

    dir_bytes = bytearray(MAX_ENTRIES * ENTRY_BYTES)
    for i, (name, kind, rows, cols, d_off, d_len, s_off, s_len) in enumerate(entries):
        nb16 = name.encode("ascii")[:15].ljust(16, b"\x00")
        rec = struct.pack("<16s4I4Q", nb16, kind, rows, cols, 0, d_off, d_len, s_off, s_len)
        assert len(rec) == ENTRY_BYTES
        dir_bytes[i * ENTRY_BYTES : (i + 1) * ENTRY_BYTES] = rec

    pad_hdr_dir = b"\x00" * (PAYLOAD_START - HEADER_BYTES - len(dir_bytes))
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(hdr_padded)
        f.write(dir_bytes)
        f.write(pad_hdr_dir)
        for chunk in payload_chunks:
            f.write(chunk)
    os.replace(tmp, out_path)

    meta = {
        "output_path": str(out_path),
        "file_bytes": cur_off,
        "mall_core_mib": round(mall_core_bytes / (1024**2), 2),
        "total_weight_vram_mib": round(total_vram_bytes / (1024**2), 2),
        "sqnr_db": sqnr_report,
        "pack_s": round(time.perf_counter() - t0, 2),
    }
    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[pack_mall_drafter] DONE in {meta['pack_s']:.2f}s | MALL core={meta['mall_core_mib']:.2f} MiB "
        f"| Total weight VRAM={meta['total_weight_vram_mib']:.2f} MiB | file={cur_off / (1024**2):.2f} MiB",
        flush=True,
    )
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack MALL-resident Nano-EAGLE3 checkpoint into G2MD binary (CPU-only).")
    ap.add_argument("--ckpt", type=Path, required=True, help="Checkpoint .pt path")
    ap.add_argument("--d2t", type=Path, required=True, help="Shortlist d2t_32768.bin path")
    ap.add_argument("--out", "--output", dest="out", type=Path, required=True, help="Output .g2md path")
    ap.add_argument("--meta-out", type=Path, default=None, help="Optional JSON metadata output")
    args = ap.parse_args(argv)
    pack_mall_drafter(args.ckpt, args.d2t, args.out, meta_out=args.meta_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

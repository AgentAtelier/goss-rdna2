#!/usr/bin/env python3
"""Pack DaisyRose-27B-BF16 native mtp.* tensors into G2MT binary (pure NumPy, CPU-only, 0 GPU).

Reads the 15 mtp.* tensors directly from BF16 safetensors, pre-adds (1.0 + w) in FP32
to all 7 RMSNorm weight vectors, and quantizes all 8 linear matrices to nl4_i8_g256
matching v_perm_b32 + sdot4 layout.
"""
from __future__ import annotations

import argparse
import json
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

MAGIC = 0x544D3247  # 'G2MT'
VERSION = 1

D_MODEL = 5120
N_HEADS = 24
N_KV_HEADS = 4
HEAD_DIM = 256
D_FF = 17408
ROPE_DIM = 64
ROPE_THETA = 10000000.0
RMS_EPS = 1e-6

NORM_KEYS = [
    ("pre_fc_norm_embedding", "mtp.pre_fc_norm_embedding.weight", (D_MODEL,)),
    ("pre_fc_norm_hidden", "mtp.pre_fc_norm_hidden.weight", (D_MODEL,)),
    ("input_layernorm", "mtp.layers.0.input_layernorm.weight", (D_MODEL,)),
    ("q_norm", "mtp.layers.0.self_attn.q_norm.weight", (HEAD_DIM,)),
    ("k_norm", "mtp.layers.0.self_attn.k_norm.weight", (HEAD_DIM,)),
    ("post_attention_layernorm", "mtp.layers.0.post_attention_layernorm.weight", (D_MODEL,)),
    ("norm", "mtp.norm.weight", (D_MODEL,)),
]

LINEAR_KEYS = [
    ("fc", "mtp.fc.weight", (D_MODEL, 2 * D_MODEL)),
    ("q_proj", "mtp.layers.0.self_attn.q_proj.weight", (N_HEADS * 2 * HEAD_DIM, D_MODEL)),
    ("k_proj", "mtp.layers.0.self_attn.k_proj.weight", (N_KV_HEADS * HEAD_DIM, D_MODEL)),
    ("v_proj", "mtp.layers.0.self_attn.v_proj.weight", (N_KV_HEADS * HEAD_DIM, D_MODEL)),
    ("o_proj", "mtp.layers.0.self_attn.o_proj.weight", (D_MODEL, N_HEADS * HEAD_DIM)),
    ("gate_proj", "mtp.layers.0.mlp.gate_proj.weight", (D_FF, D_MODEL)),
    ("up_proj", "mtp.layers.0.mlp.up_proj.weight", (D_FF, D_MODEL)),
    ("down_proj", "mtp.layers.0.mlp.down_proj.weight", (D_MODEL, D_FF)),
]


def align256(n: int) -> int:
    return (n + 255) & ~255


def load_safetensor_f32(model_dir: Path, idx_map: dict, headers: dict, key: str) -> np.ndarray:
    shard = idx_map[key]
    if shard not in headers:
        path = model_dir / shard
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        headers[shard] = (path, 8 + hdr_len, hdr)
    path, base, hdr = headers[shard]
    meta = hdr[key]
    off0, off1 = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + off0)
        raw = f.read(off1 - off0)
    if meta["dtype"] == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif meta["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif meta["dtype"] == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {meta['dtype']} for {key}")
    return arr.reshape(meta["shape"])


def quantize_pack_nl4_i8_g256(w: np.ndarray) -> tuple[bytes, bytes, float]:
    """Quantize [M, K] FP32 weight -> (packed_u32_bytes [M, K/8], scales_gm_f16_bytes [K/256, M], sqnr_db)."""
    m_dim, k_dim = w.shape
    if (m_dim % 128) != 0 or (k_dim % 256) != 0:
        raise ValueError(f"Bad shape {w.shape}: expected M%128==0 and K%256==0")
    return gp.quantize_pack_nl4_i8_g256_np(w)


def pack_native_mtp(src_dir: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    idx_map = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}

    blobs: list[bytes] = []
    for name, key, shape in NORM_KEYS:
        arr = load_safetensor_f32(src_dir, idx_map, headers, key)
        assert arr.shape == shape, f"{key}: {arr.shape} != {shape}"
        arr_p1 = (arr.astype(np.float32) + 1.0).astype("<f4", copy=False)
        blobs.append(arr_p1.tobytes())
        print(f"  norm   {name:<26} shape={str(arr.shape):<12} bytes={len(blobs[-1]):>8} (+1 pre-added)", flush=True)

    fc_diag_blob: bytes | None = None
    w_blobs: list[bytes] = []
    s_blobs: list[bytes] = []
    sqnrs = {}
    for name, key, shape in LINEAR_KEYS:
        arr = load_safetensor_f32(src_dir, idx_map, headers, key).copy()
        assert arr.shape == shape, f"{key}: {arr.shape} != {shape}"
        if name == "fc":
            idx = np.arange(D_MODEL)
            fc_diag = arr[idx, D_MODEL + idx].astype("<f4", copy=True)
            fc_diag_blob = fc_diag.tobytes()
            arr[idx, D_MODEL + idx] = 0.0
            print(f"  diag   fc_h_diag                  shape={(D_MODEL,)}       bytes={len(fc_diag_blob):>8} mean={float(fc_diag.mean()):.4f}", flush=True)
        wb, sb, sqnr = quantize_pack_nl4_i8_g256(arr)
        w_blobs.append(wb)
        s_blobs.append(sb)
        sqnrs[name] = sqnr
        print(f"  linear {name:<26} shape={str(arr.shape):<14} W={len(wb)/1048576:6.2f} MiB D={len(sb)/1024:6.1f} KiB SQNR={sqnr:5.2f} dB", flush=True)
        assert sqnr >= 19.0, f"Low SQNR {sqnr:.2f} dB for {name}"

    assert fc_diag_blob is not None
    blobs.append(fc_diag_blob)
    blobs.extend(w_blobs)
    blobs.extend(s_blobs)
    assert len(blobs) == 24

    hdr_size = 512
    cur = hdr_size
    offsets = []
    sizes = []
    for b in blobs:
        offsets.append(cur)
        sizes.append(len(b))
        cur = align256(cur + len(b))

    hdr = bytearray(hdr_size)
    struct.pack_into(
        "<8I2f6I",
        hdr,
        0,
        MAGIC,
        VERSION,
        D_MODEL,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        D_FF,
        ROPE_DIM,
        ROPE_THETA,
        RMS_EPS,
        0, 0, 0, 0, 0, 0,
    )
    for i in range(24):
        struct.pack_into("<2Q", hdr, 64 + i * 16, offsets[i], sizes[i])

    out_buf = bytearray(cur)
    out_buf[0:hdr_size] = hdr
    for off, b in zip(offsets, blobs):
        out_buf[off : off + len(b)] = b

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(out_buf)
    os.replace(tmp, out_path)
    dt = time.perf_counter() - t0
    min_sqnr = min(sqnrs.values())
    print(f"Wrote {out_path} ({cur / 1048576:.2f} MiB, min_SQNR={min_sqnr:.2f} dB) in {dt:.2f} s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack native mtp.* tensors into G2MT binary (pure NumPy, CPU-only).")
    ap.add_argument("--src", "--bf16-dir", dest="src", type=Path, required=True, help="BF16 safetensors directory")
    ap.add_argument("--out", "--output", dest="out", type=Path, required=True, help="Output .g2mt path")
    args = ap.parse_args(argv)
    pack_native_mtp(args.src, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

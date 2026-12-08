#!/usr/bin/env python3
"""goss_pack.py — Streaming CPU-only .goss v1/v2 packer for DaisyRose-27B-BF16 -> gfx1030.

Strictly CPU-only (ZERO GPU usage), streaming one tensor (and row chunks for large
matrices) at a time so peak RAM stays well below 1.5 GiB.

Container specification:
  1. Unrotated residual stream (primal basis; gamma = 1 + w stored in RMSNorms).
  2. Deterministic block-1024 randomized Walsh-Hadamard (H_1024, fixed seed)
     right-folded offline into all 2D trunk linear projections,
     and optionally into W4_G256 output.weight (--head-tier w4_g256 --head-h1024).
  3. SymW4G256 (16-level signed INT4 [-8, +7], OptClip, [K/256, M] FP16 scales)
     or Nl4I8G256 (calibrated via calibrate_pack_nl4.py).
  4. Optional --head-tier {w8_row,w4_g256} and --head-h1024 for output.weight (default w8_row).
  5. `.goss` v2 (default) sets explicit trunk_encoding, rope_dim, rope_theta,
     rms_norm_eps, quant_group_size, head_tier, head_flags, and optional payload_sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import token_remap as tr_mod  # noqa: E402

try:
    from safetensors import safe_open as _hf_safe_open  # type: ignore
except ImportError:
    _hf_safe_open = None


# =============================================================================
# Binary Format Constants (must match include/goss/goss_format.h bit-for-bit)
# =============================================================================
GOSS_MAGIC = b"GOSS"
SF1_MAGIC = b"SF1\x00"
GOSS_VERSION_V1 = 1
GOSS_VERSION_V2 = 2
GOSS_VERSION = GOSS_VERSION_V1
GOSS_HEADER_BYTES = 4096
GOSS_DESC_BYTES = 128
GOSS_PAYLOAD_ALIGN = 256
GOSS_W4_GROUP_SIZE = 256
GOSS_DEFAULT_H_BLOCK = 1024
GOSS_DEFAULT_H_SEED = 0

TIER_W4_ROW = 0
TIER_W4_G256 = 1
TIER_W8_ROW = 2
TIER_F16 = 3
TIER_F32 = 4

TIER_NAMES = {
    TIER_W4_ROW: "W4_ROW",
    TIER_W4_G256: "W4_G256",
    TIER_W8_ROW: "W8_ROW",
    TIER_F16: "F16",
    TIER_F32: "F32",
}

TRUNK_ENC_UNSPECIFIED = 0
TRUNK_ENC_W4 = 1
TRUNK_ENC_NL4 = 2

GOSS_HDR_FLAG_SOA_SPLIT = 1 << 0
GOSS_HDR_FLAG_GDN_V_TILED = 1 << 1

GOSS_FLAG_NONE = 0
GOSS_FLAG_H1024_ROTATED = 1 << 0
GOSS_FLAG_SCALE_GROUP_MAJOR = 1 << 1
GOSS_FLAG_GDN_V_TILED = 1 << 2
GOSS_FLAG_NORM_PLUS_ONE = 1 << 3
GOSS_FLAG_VOCAB_SLICED = 1 << 4
GOSS_FLAG_INT4_FULL_RANGE = 1 << 5
GOSS_FLAG_NL4_LLOYD_I8 = 1 << 6

OPTCLIP_ALPHAS = (0.50, 0.58, 0.66, 0.74, 0.82, 0.90, 0.96, 1.00)

# Exact symmetric 16-level INT8 Gaussian Lloyd-Max codebook (gfx1030 v_perm_b32 + sdot4)
LLOYD_INT8_SORTED = (-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127)
LLOYD_MAG = (6, 18, 31, 44, 58, 75, 96, 127)
IDX_TO_NIBBLE = (15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7)

# Header prefix before header_dir_sha256: 4s + 9I + 4Q + 10I = 112 B
HEADER_PREFIX_FMT = "<4s9I4Q10I"
assert struct.calcsize(HEADER_PREFIX_FMT) == 112

HEADER_FULL_FMT = "<4s9I4Q10I32s3952s"
assert struct.calcsize(HEADER_FULL_FMT) == GOSS_HEADER_BYTES

# v2 extends bytes [144..200) with rope_dim(I), rope_theta(f), rms_norm_eps(f),
# quant_group_size(I), head_tier(I), head_flags(I), payload_sha256(32s), reserved(3896s)
HEADER_V2_FMT = "<4s9I4Q10I32sIff3I32s3896s"
assert struct.calcsize(HEADER_V2_FMT) == GOSS_HEADER_BYTES

# Descriptor: 64s + 4I + 4Q + 2Q = 128 B
DESC_FMT = "<64s4I4Q2Q"
assert struct.calcsize(DESC_FMT) == GOSS_DESC_BYTES


def align_up(val: int, align: int = GOSS_PAYLOAD_ALIGN) -> int:
    return (val + (align - 1)) & ~(align - 1)


def expected_data_bytes(tier: int, rows: int, cols: int) -> int:
    if tier in (TIER_W4_ROW, TIER_W4_G256):
        assert cols % 8 == 0, f"W4 cols={cols} must be divisible by 8"
        return rows * (cols // 8) * 4
    if tier == TIER_W8_ROW:
        assert cols % 4 == 0, f"W8 cols={cols} must be divisible by 4"
        return rows * (cols // 4) * 4
    if tier == TIER_F16:
        return rows * cols * 2
    if tier == TIER_F32:
        return rows * cols * 4
    raise ValueError(f"Unknown tier {tier}")


def expected_scale_bytes(tier: int, rows: int, cols: int) -> int:
    if tier in (TIER_W4_ROW, TIER_W8_ROW):
        return rows * 4
    if tier == TIER_W4_G256:
        assert cols % GOSS_W4_GROUP_SIZE == 0, f"W4_G256 cols={cols} must be divisible by 256"
        return (cols // GOSS_W4_GROUP_SIZE) * rows * 2
    if tier in (TIER_F16, TIER_F32):
        return 0
    raise ValueError(f"Unknown tier {tier}")


# =============================================================================
# Streaming Safetensors Reader (supports safetensors.safe_open + zero-dep fallback)
# =============================================================================
class SafeTensorShard:
    """Streaming single-shard safetensors reader supporting arbitrary row slicing."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len))
        self.data_base = 8 + hdr_len
        self._hf_handle = None
        if _hf_safe_open is not None:
            try:
                self._hf_handle = _hf_safe_open(str(path), framework="numpy", device="cpu")
            except Exception:
                self._hf_handle = None

    def close(self) -> None:
        if self._hf_handle is not None:
            try:
                self._hf_handle.__exit__(None, None, None)
            except Exception:
                pass
            self._hf_handle = None

    def info(self, name: str) -> Tuple[List[int], str, Tuple[int, int]]:
        meta = self.header[name]
        return list(meta["shape"]), meta["dtype"], tuple(meta["data_offsets"])

    @staticmethod
    def _decode_raw_to_f32(raw: bytes, dtype: str) -> np.ndarray:
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")

    def read_tensor_f32(self, name: str) -> np.ndarray:
        shape, dtype, (o0, o1) = self.info(name)
        if self._hf_handle is not None and dtype in ("F32", "F16"):
            arr = self._hf_handle.get_tensor(name)
            return arr.astype(np.float32, copy=True)
        with open(self.path, "rb") as f:
            f.seek(self.data_base + o0)
            raw = f.read(o1 - o0)
        return self._decode_raw_to_f32(raw, dtype).reshape(shape)

    def read_row_range_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        shape, dtype, (o0, _o1) = self.info(name)
        assert len(shape) == 2, f"Expected 2D tensor for row slice, got {shape}"
        r1 = min(r1, shape[0])
        cols = shape[1]
        elem_sz = 2 if dtype in ("BF16", "F16") else 4
        byte_off = o0 + r0 * cols * elem_sz
        nbytes = (r1 - r0) * cols * elem_sz
        if self._hf_handle is not None and dtype in ("F32", "F16"):
            sl = self._hf_handle.get_slice(name)
            return np.asarray(sl[r0:r1], dtype=np.float32)
        with open(self.path, "rb") as f:
            f.seek(self.data_base + byte_off)
            raw = f.read(nbytes)
        return self._decode_raw_to_f32(raw, dtype).reshape(r1 - r0, cols)

    def read_indexed_rows_f32(self, name: str, row_indices: np.ndarray) -> np.ndarray:
        """Read arbitrary sorted row indices from a 2D tensor with bounded RAM."""
        shape, dtype, (o0, _o1) = self.info(name)
        assert len(shape) == 2
        cols = shape[1]
        elem_sz = 2 if dtype in ("BF16", "F16") else 4
        row_bytes = cols * elem_sz
        n = len(row_indices)
        out = np.empty((n, cols), dtype=np.float32)
        if n == 0:
            return out

        idx = np.asarray(row_indices, dtype=np.int64)
        diffs = np.diff(idx)
        splits = np.flatnonzero(diffs != 1) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n]))

        with open(self.path, "rb") as f:
            for s, e in zip(starts, ends):
                r_start = int(idx[s])
                count = int(e - s)
                f.seek(self.data_base + o0 + r_start * row_bytes)
                raw = f.read(count * row_bytes)
                out[s:e] = self._decode_raw_to_f32(raw, dtype).reshape(count, cols)
        return out


class ShardPool:
    """Caches only parsed shard JSON headers; opens shard on demand."""

    def __init__(self, bf16_dir: Path):
        self.bf16_dir = bf16_dir
        idx_path = bf16_dir / "model.safetensors.index.json"
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._shards: Dict[str, SafeTensorShard] = {}

    def shard_for(self, hf_name: str) -> SafeTensorShard:
        shard_file = self.weight_map[hf_name]
        shard = self._shards.get(shard_file)
        if shard is None:
            shard = SafeTensorShard(self.bf16_dir / shard_file)
            self._shards[shard_file] = shard
        return shard

    def info(self, hf_name: str) -> Tuple[List[int], str, Tuple[int, int]]:
        return self.shard_for(hf_name).info(hf_name)

    def read_tensor_f32(self, hf_name: str) -> np.ndarray:
        return self.shard_for(hf_name).read_tensor_f32(hf_name)

    def read_row_range_f32(self, hf_name: str, r0: int, r1: int) -> np.ndarray:
        return self.shard_for(hf_name).read_row_range_f32(hf_name, r0, r1)

    def read_indexed_rows_f32(self, hf_name: str, row_indices: np.ndarray) -> np.ndarray:
        return self.shard_for(hf_name).read_indexed_rows_f32(hf_name, row_indices)

    def close(self) -> None:
        for s in self._shards.values():
            s.close()
        self._shards.clear()


# =============================================================================
# Deterministic H_1024 Transform & Hardware-Native Quantizers
# =============================================================================
def goss_sign_vec(k_dim: int, h_seed: int = GOSS_DEFAULT_H_SEED) -> np.ndarray:
    """Exact bit-for-bit match to goss::goss_sign(k, h_seed) in goss_format.h."""
    k = np.arange(k_dim, dtype=np.uint32)
    h = (k ^ np.uint32(h_seed)) * np.uint32(2654435761)
    h ^= h >> np.uint32(16)
    h *= np.uint32(2246822519)
    return np.where((h & np.uint32(1)) != 0, np.float32(-1.0), np.float32(1.0))


def fwht_block_inplace(x: np.ndarray, block: int = GOSS_DEFAULT_H_BLOCK) -> np.ndarray:
    """Exact orthonormal radix-2 butterfly FWHT along last axis of 2D float32 array."""
    rows, k_dim = x.shape
    assert k_dim % block == 0, f"K={k_dim} not divisible by block={block}"
    n_blk = k_dim // block
    y = x.reshape(rows, n_blk, block)
    h = 1
    while h < block:
        v = y.reshape(rows, n_blk, block // (2 * h), 2, h)
        a = v[:, :, :, 0, :].copy()
        b = v[:, :, :, 1, :]
        v[:, :, :, 0, :] = a + b
        v[:, :, :, 1, :] = a - b
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(block))
    return x


def quantize_w4_g256_chunk(
    w_chunk: np.ndarray,
    opt_clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [R, K] chunk into W4_G256 ([-8, +7], 8-point MSE OptClip)."""
    r_cnt, k_dim = w_chunk.shape
    n_grp = k_dim // GOSS_W4_GROUP_SIZE
    b = w_chunk.reshape(r_cnt, n_grp, GOSS_W4_GROUP_SIZE)
    amax = np.max(np.abs(b), axis=-1, keepdims=True)

    if opt_clip:
        best_err = np.full(amax.shape, np.inf, dtype=np.float32)
        best_q = np.zeros_like(b, dtype=np.int8)
        best_s16 = np.zeros(amax.shape, dtype=np.float16)
        for alpha in OPTCLIP_ALPHAS:
            c = np.maximum(amax * np.float32(alpha), np.float32(1e-12))
            s16 = (c * np.float32(1.0 / 7.5)).astype(np.float16)
            s32 = s16.astype(np.float32)
            inv = np.where(s32 > 0.0, np.float32(1.0) / np.where(s32 > 0.0, s32, np.float32(1.0)), np.float32(0.0))
            q_f = np.clip(np.rint(b * inv), -8.0, 7.0)
            diff = b - q_f * s32
            err = np.sum(diff * diff, axis=-1, keepdims=True)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s16 = np.where(better, s16, best_s16)
            best_q = np.where(better, q_f.astype(np.int8), best_q)
        q_i8 = best_q
        scales_f16 = best_s16.reshape(r_cnt, n_grp)
    else:
        s16 = (amax * np.float32(1.0 / 7.5)).astype(np.float16)
        s32 = s16.astype(np.float32)
        inv = np.where(s32 > 0.0, np.float32(1.0) / np.where(s32 > 0.0, s32, np.float32(1.0)), np.float32(0.0))
        q_i8 = np.clip(np.rint(b * inv), -8.0, 7.0).astype(np.int8)
        scales_f16 = s16.reshape(r_cnt, n_grp)

    u = q_i8.reshape(r_cnt, k_dim // 8, 8).astype(np.uint32) & np.uint32(0xF)
    packed = (
        u[:, :, 0]
        | (u[:, :, 1] << np.uint32(4))
        | (u[:, :, 2] << np.uint32(8))
        | (u[:, :, 3] << np.uint32(12))
        | (u[:, :, 4] << np.uint32(16))
        | (u[:, :, 5] << np.uint32(20))
        | (u[:, :, 6] << np.uint32(24))
        | (u[:, :, 7] << np.uint32(28))
    ).astype(np.int32)
    return packed, scales_f16


def quantize_w8_row_chunk(w_chunk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [R, K] chunk into W8_ROW ([-127, +127], per-row fp32 scale)."""
    amax = np.max(np.abs(w_chunk), axis=-1)
    scales = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0.0, np.float32(127.0) / np.where(amax > 0.0, amax, np.float32(1.0)), np.float32(0.0))
    q_i8 = np.clip(np.rint(w_chunk * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return q_i8, scales


def pack_nl4_indices_to_u32_np(idx_2d: np.ndarray) -> np.ndarray:
    """Pack sorted bucketize indices [M, K] (0..15) -> hardware uint32 [M, K//8] (<u4).

    k0..k3 occupy even nibbles (shifts 0, 8, 16, 24); k4..k7 occupy odd nibbles (4, 12, 20, 28).
    """
    m_dim, k_dim = idx_2d.shape
    if k_dim % 8 != 0:
        raise ValueError(f"K={k_dim} must be divisible by 8")
    lut = np.asarray(IDX_TO_NIBBLE, dtype=np.uint32)
    nib = lut[idx_2d].reshape(m_dim, k_dim // 8, 8)
    packed = (
        nib[:, :, 0]
        | (nib[:, :, 4] << np.uint32(4))
        | (nib[:, :, 1] << np.uint32(8))
        | (nib[:, :, 5] << np.uint32(12))
        | (nib[:, :, 2] << np.uint32(16))
        | (nib[:, :, 6] << np.uint32(20))
        | (nib[:, :, 3] << np.uint32(24))
        | (nib[:, :, 7] << np.uint32(28))
    )
    return np.ascontiguousarray(packed, dtype="<u4")


def quantize_pack_nl4_i8_g256_np(w: np.ndarray) -> Tuple[bytes, bytes, float]:
    """Pure-NumPy NL4_I8_G256 OptClip quantizer returning (packed_u32_bytes, scales_gm_f16_bytes, sqnr_db)."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    m_dim, k_dim = wf.shape
    if k_dim % GOSS_W4_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {GOSS_W4_GROUP_SIZE}")
    n_grp = k_dim // GOSS_W4_GROUP_SIZE

    levels = np.asarray(LLOYD_INT8_SORTED, dtype=np.float32) / np.float32(127.0)
    mids = np.ascontiguousarray(0.5 * (levels[:-1] + levels[1:]), dtype=np.float32)

    wg = wf.reshape(m_dim, n_grp, GOSS_W4_GROUP_SIZE)
    amax = np.maximum(np.max(np.abs(wg), axis=-1, keepdims=True), np.float32(1e-12))
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_s16 = np.zeros(amax.shape, dtype=np.float16)

    for a in OPTCLIP_ALPHAS:
        s16 = (amax * np.float32(a)).astype(np.float16)
        s32 = s16.astype(np.float32)
        inv = np.where(s32 > 0.0, np.float32(1.0) / np.maximum(s32, np.float32(1e-38)), np.float32(0.0))
        idx = np.searchsorted(mids, wg * inv, side="left")
        hat = levels[idx] * s32
        err = np.sum((wg - hat) ** 2, axis=-1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s16 = np.where(better, s16, best_s16)

    s32 = best_s16.astype(np.float32)
    inv = np.where(s32 > 0.0, np.float32(1.0) / np.maximum(s32, np.float32(1e-38)), np.float32(0.0))
    idx = np.searchsorted(mids, wg * inv, side="left").reshape(m_dim, k_dim)
    w_hat = (levels[idx.reshape(m_dim, n_grp, GOSS_W4_GROUP_SIZE)] * s32).reshape(m_dim, k_dim)

    sig = float(np.sum(wf.astype(np.float64) ** 2))
    err_sum = float(np.sum((wf.astype(np.float64) - w_hat.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig / max(err_sum, 1e-30)) if sig > 0.0 else 99.0

    packed_bytes = pack_nl4_indices_to_u32_np(idx).tobytes()
    scales_gm = np.ascontiguousarray(best_s16.squeeze(-1).T, dtype="<f2")
    return packed_bytes, scales_gm.tobytes(), sqnr


def reorder_v_heads_rows(arr: np.ndarray, n_k: int, n_v_per_k: int, head_dim: int) -> np.ndarray:
    """Reorder dim 0 from grouped (n_k, n_v_per_k, head_dim) -> tiled (n_v_per_k, n_k, head_dim)."""
    rest = arr.shape[1:]
    return (
        arr.reshape(n_k, n_v_per_k, head_dim, *rest)
        .transpose(1, 0, *range(2, 3 + len(rest)))
        .reshape(arr.shape)
        .copy()
    )


def reorder_v_heads_cols(arr: np.ndarray, n_k: int, n_v_per_k: int, head_dim: int) -> np.ndarray:
    """Reorder dim 1 from grouped (n_k, n_v_per_k, head_dim) -> tiled (n_v_per_k, n_k, head_dim)."""
    rows = arr.shape[0]
    return (
        arr.reshape(rows, n_k, n_v_per_k, head_dim)
        .transpose(0, 2, 1, 3)
        .reshape(rows, -1)
        .copy()
    )


# =============================================================================
# Tensor Manifest Builder & Container Parser
# =============================================================================
@dataclass
class TensorSpec:
    name: str
    tier: int
    flags: int
    rows: int
    cols: int
    kind: str
    hf_sources: Tuple[str, ...]
    data_offset: int = 0
    data_bytes: int = 0
    scale_offset: int = 0
    scale_bytes: int = 0


def build_tensor_manifest(
    cfg: dict,
    vocab_size: int,
    n_layers: int,
    head_tier: int,
    pool: ShardPool,
    head_h1024: bool = False,
    arch=None,
) -> Tuple[List[TensorSpec], dict]:
    if arch is None:
        from arch_qwen35 import Qwen35Hybrid
        arch = Qwen35Hybrid()
    tc = cfg["text_config"]
    d_model = int(tc["hidden_size"])
    d_ff = int(tc["intermediate_size"])
    full_interval = int(tc["full_attention_interval"])
    ssm_d_state = int(tc["linear_key_head_dim"])
    ssm_n_group = int(tc["linear_num_key_heads"])
    ssm_dt_rank = int(tc["linear_num_value_heads"])
    ssm_d_conv = int(tc["linear_conv_kernel_dim"])
    head_dim = int(tc["head_dim"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    layer_types = tc["layer_types"]
    rope_dim, rope_theta, rms_norm_eps = arch.extract_rope_and_norm(cfg)

    q_dim_gdn = ssm_n_group * ssm_d_state
    v_dim_gdn = ssm_dt_rank * ssm_d_state
    conv_dim = 2 * q_dim_gdn + v_dim_gdn
    qkvz_rows = conv_dim + v_dim_gdn

    specs: List[TensorSpec] = []

    def add(name: str, tier: int, flags: int, rows: int, cols: int, kind: str, hf_sources: Tuple[str, ...]):
        for src in hf_sources:
            if src not in pool.weight_map:
                raise KeyError(f"Expected BF16 tensor missing from index: {src}")
        specs.append(TensorSpec(name=name, tier=tier, flags=flags, rows=rows, cols=cols, kind=kind, hf_sources=hf_sources))

    add("token_embd.weight", TIER_F16, GOSS_FLAG_VOCAB_SLICED, vocab_size, d_model, "vocab_f16", (arch.embed_name,))
    w4_rot_flags = GOSS_FLAG_H1024_ROTATED | GOSS_FLAG_SCALE_GROUP_MAJOR | GOSS_FLAG_INT4_FULL_RANGE

    for il in range(n_layers):
        p = arch.layer_prefix(il)
        is_linear = layer_types[il] == "linear_attention"

        add(f"blk.{il}.attn_norm.weight", TIER_F32, GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1", (f"{p}.input_layernorm.weight",))

        if is_linear:
            add(f"blk.{il}.attn_qkv_gate.weight", TIER_W4_G256, w4_rot_flags | GOSS_FLAG_GDN_V_TILED, qkvz_rows, d_model, "gdn_qkv_gate",
                (f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight"))
            add(f"blk.{il}.ssm_beta_alpha.weight", TIER_W4_G256, w4_rot_flags | GOSS_FLAG_GDN_V_TILED, 2 * ssm_dt_rank, d_model, "gdn_beta_alpha",
                (f"{p}.linear_attn.in_proj_b.weight", f"{p}.linear_attn.in_proj_a.weight"))
            add(f"blk.{il}.ssm_conv1d.weight", TIER_F32, GOSS_FLAG_GDN_V_TILED, conv_dim, ssm_d_conv, "gdn_conv1d",
                (f"{p}.linear_attn.conv1d.weight",))
            add(f"blk.{il}.ssm_a", TIER_F32, GOSS_FLAG_GDN_V_TILED, ssm_dt_rank, 1, "gdn_ssm_a",
                (f"{p}.linear_attn.A_log",))
            add(f"blk.{il}.ssm_dt.bias", TIER_F32, GOSS_FLAG_GDN_V_TILED, ssm_dt_rank, 1, "gdn_dt_bias",
                (f"{p}.linear_attn.dt_bias",))
            add(f"blk.{il}.ssm_norm.weight", TIER_F32, GOSS_FLAG_NONE, ssm_d_state, 1, "f32_direct",
                (f"{p}.linear_attn.norm.weight",))
            add(f"blk.{il}.ssm_out.weight", TIER_W4_G256, w4_rot_flags | GOSS_FLAG_GDN_V_TILED, d_model, v_dim_gdn, "gdn_out",
                (f"{p}.linear_attn.out_proj.weight",))
        else:
            add(f"blk.{il}.attn_q.weight", TIER_W4_G256, w4_rot_flags, n_heads * head_dim * 2, d_model, "linear_w4_g256",
                (f"{p}.self_attn.q_proj.weight",))
            add(f"blk.{il}.attn_k.weight", TIER_W4_G256, w4_rot_flags, n_kv_heads * head_dim, d_model, "linear_w4_g256",
                (f"{p}.self_attn.k_proj.weight",))
            add(f"blk.{il}.attn_v.weight", TIER_W4_G256, w4_rot_flags, n_kv_heads * head_dim, d_model, "linear_w4_g256",
                (f"{p}.self_attn.v_proj.weight",))
            add(f"blk.{il}.attn_output.weight", TIER_W4_G256, w4_rot_flags, d_model, n_heads * head_dim, "linear_w4_g256",
                (f"{p}.self_attn.o_proj.weight",))
            add(f"blk.{il}.attn_q_norm.weight", TIER_F32, GOSS_FLAG_NORM_PLUS_ONE, head_dim, 1, "norm_plus1",
                (f"{p}.self_attn.q_norm.weight",))
            add(f"blk.{il}.attn_k_norm.weight", TIER_F32, GOSS_FLAG_NORM_PLUS_ONE, head_dim, 1, "norm_plus1",
                (f"{p}.self_attn.k_norm.weight",))

        add(f"blk.{il}.post_attention_norm.weight", TIER_F32, GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1",
            (f"{p}.post_attention_layernorm.weight",))
        add(f"blk.{il}.ffn_gate.weight", TIER_W4_G256, w4_rot_flags, d_ff, d_model, "linear_w4_g256",
            (f"{p}.mlp.gate_proj.weight",))
        add(f"blk.{il}.ffn_up.weight", TIER_W4_G256, w4_rot_flags, d_ff, d_model, "linear_w4_g256",
            (f"{p}.mlp.up_proj.weight",))
        add(f"blk.{il}.ffn_down.weight", TIER_W4_G256, w4_rot_flags, d_model, d_ff, "linear_w4_g256",
            (f"{p}.mlp.down_proj.weight",))

    add("output_norm.weight", TIER_F32, GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1", (arch.final_norm_name,))
    if head_tier == TIER_W8_ROW:
        if head_h1024:
            raise ValueError("head_h1024 requires TIER_W4_G256")
        head_flags = GOSS_FLAG_VOCAB_SLICED
        head_kind = "vocab_w8_row"
    elif head_tier == TIER_W4_G256:
        if head_h1024:
            head_flags = (
                GOSS_FLAG_VOCAB_SLICED
                | GOSS_FLAG_H1024_ROTATED
                | GOSS_FLAG_SCALE_GROUP_MAJOR
                | GOSS_FLAG_INT4_FULL_RANGE
            )
            head_kind = "vocab_w4_g256_h1024"
        else:
            head_flags = GOSS_FLAG_VOCAB_SLICED | GOSS_FLAG_SCALE_GROUP_MAJOR | GOSS_FLAG_INT4_FULL_RANGE
            head_kind = "vocab_w4_g256"
    else:
        raise ValueError(f"Unsupported head_tier={head_tier}")

    add("output.weight", head_tier, head_flags, vocab_size, d_model, head_kind, (arch.lm_head_name,))

    dir_offset = GOSS_HEADER_BYTES
    remap_offset = align_up(dir_offset + len(specs) * GOSS_DESC_BYTES, GOSS_PAYLOAD_ALIGN)
    payload_offset = align_up(remap_offset + vocab_size * 4, GOSS_PAYLOAD_ALIGN)

    cur = payload_offset
    for sp in specs:
        sp.data_bytes = expected_data_bytes(sp.tier, sp.rows, sp.cols)
        sp.scale_bytes = expected_scale_bytes(sp.tier, sp.rows, sp.cols)
        sp.data_offset = cur
        cur = align_up(cur + sp.data_bytes, GOSS_PAYLOAD_ALIGN)

    scale_region_offset = cur
    for sp in specs:
        if sp.scale_bytes > 0:
            sp.scale_offset = cur
            cur = align_up(cur + sp.scale_bytes, GOSS_PAYLOAD_ALIGN)
        else:
            sp.scale_offset = 0

    file_bytes = cur

    layout = {
        "d_model": d_model,
        "d_ff": d_ff,
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "orig_vocab_size": int(tc["vocab_size"]),
        "full_attn_interval": full_interval,
        "ssm_d_state": ssm_d_state,
        "ssm_n_group": ssm_n_group,
        "ssm_dt_rank": ssm_dt_rank,
        "ssm_d_conv": ssm_d_conv,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_dim": rope_dim,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "head_tier": head_tier,
        "head_flags": head_flags,
        "dir_offset": dir_offset,
        "remap_offset": remap_offset,
        "payload_offset": payload_offset,
        "scale_region_offset": scale_region_offset,
        "file_bytes": file_bytes,
    }
    return specs, layout


def verify_source_shapes(specs: List[TensorSpec], pool: ShardPool, layout: dict) -> None:
    """Verify every referenced BF16 tensor exists and has the exact expected shape."""
    orig_v = layout["orig_vocab_size"]
    d_model = layout["d_model"]
    for sp in specs:
        if sp.kind in ("vocab_f16", "vocab_w8_row", "vocab_w4_g256", "vocab_w4_g256_h1024"):
            shape, _dt, _ = pool.info(sp.hf_sources[0])
            assert shape == [orig_v, d_model], f"{sp.hf_sources[0]} shape {shape} != [{orig_v}, {d_model}]"
        elif sp.kind in ("gdn_qkv_gate", "gdn_beta_alpha"):
            s0, _, _ = pool.info(sp.hf_sources[0])
            s1, _, _ = pool.info(sp.hf_sources[1])
            assert s0[1] == sp.cols and s1[1] == sp.cols and s0[0] + s1[0] == sp.rows
        elif sp.kind == "gdn_conv1d":
            s0, _, _ = pool.info(sp.hf_sources[0])
            assert s0 == [sp.rows, 1, sp.cols], f"{sp.hf_sources[0]} shape {s0}"
        elif sp.cols == 1:
            s0, _, _ = pool.info(sp.hf_sources[0])
            assert s0 == [sp.rows], f"{sp.hf_sources[0]} shape {s0} != [{sp.rows}]"
        else:
            s0, _, _ = pool.info(sp.hf_sources[0])
            assert s0 == [sp.rows, sp.cols], f"{sp.hf_sources[0]} shape {s0} != [{sp.rows}, {sp.cols}]"


def serialize_header_and_dir(
    specs: List[TensorSpec],
    layout: dict,
    remap: np.ndarray,
    h_block: int,
    h_seed: int,
    format_version: int = GOSS_VERSION_V2,
    trunk_encoding: Optional[int] = None,
    payload_sha256: bytes = b"\x00" * 32,
) -> Tuple[bytes, bytes, bytes, bytes]:
    """Build exact v1 or v2 binary header (with SHA-256), tensor directory, and token_remap bytes."""
    if format_version not in (GOSS_VERSION_V1, GOSS_VERSION_V2):
        raise ValueError(f"Unsupported format_version={format_version}")
    if trunk_encoding is None:
        trunk_encoding = TRUNK_ENC_UNSPECIFIED if format_version == GOSS_VERSION_V1 else TRUNK_ENC_W4
    if format_version == GOSS_VERSION_V1 and trunk_encoding != TRUNK_ENC_UNSPECIFIED:
        raise ValueError("v1 header requires trunk_encoding=0")
    if format_version == GOSS_VERSION_V2 and trunk_encoding not in (TRUNK_ENC_W4, TRUNK_ENC_NL4):
        raise ValueError(f"v2 header requires trunk_encoding 1 or 2, got {trunk_encoding}")
    if len(payload_sha256) != 32:
        raise ValueError("payload_sha256 must be exactly 32 bytes")

    dir_chunks = []
    for sp in specs:
        name_b = sp.name.encode("ascii")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {sp.name}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))
        dir_chunks.append(
            struct.pack(
                DESC_FMT,
                name_padded,
                sp.tier,
                sp.flags,
                sp.rows,
                sp.cols,
                sp.data_offset,
                sp.data_bytes,
                sp.scale_offset,
                sp.scale_bytes,
                0,
                0,
            )
        )
    dir_bytes = b"".join(dir_chunks)
    remap_bytes = np.ascontiguousarray(remap, dtype="<u4").tobytes()

    hdr_flags = GOSS_HDR_FLAG_SOA_SPLIT | GOSS_HDR_FLAG_GDN_V_TILED
    zero_hash = b"\x00" * 32

    if format_version == GOSS_VERSION_V1:
        hdr_zeroed = struct.pack(
            HEADER_FULL_FMT,
            GOSS_MAGIC,
            GOSS_VERSION_V1,
            layout["d_model"],
            layout["d_ff"],
            layout["n_layers"],
            layout["vocab_size"],
            h_block,
            h_seed,
            len(specs),
            hdr_flags,
            layout["dir_offset"],
            layout["remap_offset"],
            layout["payload_offset"],
            layout["file_bytes"],
            layout["orig_vocab_size"],
            layout["full_attn_interval"],
            layout["ssm_d_state"],
            layout["ssm_n_group"],
            layout["ssm_dt_rank"],
            layout["ssm_d_conv"],
            layout["head_dim"],
            layout["n_heads"],
            layout["n_kv_heads"],
            TRUNK_ENC_UNSPECIFIED,
            zero_hash,
            b"\x00" * 3952,
        )
    else:
        head_spec = specs[-1]
        head_tier = int(layout.get("head_tier", head_spec.tier))
        head_flags = int(layout.get("head_flags", head_spec.flags))
        hdr_zeroed = struct.pack(
            HEADER_V2_FMT,
            GOSS_MAGIC,
            GOSS_VERSION_V2,
            layout["d_model"],
            layout["d_ff"],
            layout["n_layers"],
            layout["vocab_size"],
            h_block,
            h_seed,
            len(specs),
            hdr_flags,
            layout["dir_offset"],
            layout["remap_offset"],
            layout["payload_offset"],
            layout["file_bytes"],
            layout["orig_vocab_size"],
            layout["full_attn_interval"],
            layout["ssm_d_state"],
            layout["ssm_n_group"],
            layout["ssm_dt_rank"],
            layout["ssm_d_conv"],
            layout["head_dim"],
            layout["n_heads"],
            layout["n_kv_heads"],
            trunk_encoding,
            zero_hash,
            int(layout.get("rope_dim", 64)),
            float(layout.get("rope_theta", 10000000.0)),
            float(layout.get("rms_norm_eps", 1e-6)),
            GOSS_W4_GROUP_SIZE,
            head_tier,
            head_flags,
            payload_sha256,
            b"\x00" * 3896,
        )
    assert len(hdr_zeroed) == GOSS_HEADER_BYTES

    h = hashlib.sha256()
    h.update(hdr_zeroed)
    h.update(dir_bytes)
    h.update(remap_bytes)
    digest = h.digest()

    hdr_final = hdr_zeroed[:112] + digest + hdr_zeroed[144:]
    assert len(hdr_final) == GOSS_HEADER_BYTES
    return hdr_final, dir_bytes, remap_bytes, digest


def pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError("os.pwrite returned 0")
        written += n


def hash_fd_range(fd: int, offset: int, length: int, chunk_bytes: int = 8 << 20) -> bytes:
    """Compute raw 32-byte SHA-256 of [offset, offset+length) via pread."""
    h = hashlib.sha256()
    done = 0
    while done < length:
        take = min(chunk_bytes, length - done)
        buf = os.pread(fd, take, offset + done)
        if not buf:
            raise EOFError(f"Unexpected EOF hashing fd at offset {offset + done}")
        h.update(buf)
        done += len(buf)
    return h.digest()


def parse_goss_container(path: Path) -> Tuple[dict, List[TensorSpec], np.ndarray]:
    """Parse a `.goss` v1/v2 or `SF1\\0` header, tensor directory, and token_remap."""
    with open(path, "rb") as f:
        raw_hdr = f.read(GOSS_HEADER_BYTES)
        if len(raw_hdr) != GOSS_HEADER_BYTES:
            raise ValueError(f"Short .goss header in {path}")
        vals = struct.unpack(HEADER_V2_FMT, raw_hdr)
        magic = vals[0]
        if magic not in (GOSS_MAGIC, SF1_MAGIC):
            raise ValueError(f"Invalid magic {magic!r} in {path}")
        hdr = {
            "magic": magic,
            "version": int(vals[1]),
            "d_model": int(vals[2]),
            "d_ff": int(vals[3]),
            "n_layers": int(vals[4]),
            "vocab_size": int(vals[5]),
            "h_block": int(vals[6]),
            "h_seed": int(vals[7]),
            "tensor_count": int(vals[8]),
            "flags": int(vals[9]),
            "dir_offset": int(vals[10]),
            "remap_offset": int(vals[11]),
            "payload_offset": int(vals[12]),
            "file_bytes": int(vals[13]),
            "orig_vocab_size": int(vals[14]),
            "full_attn_interval": int(vals[15]),
            "ssm_d_state": int(vals[16]),
            "ssm_n_group": int(vals[17]),
            "ssm_dt_rank": int(vals[18]),
            "ssm_d_conv": int(vals[19]),
            "head_dim": int(vals[20]),
            "n_heads": int(vals[21]),
            "n_kv_heads": int(vals[22]),
            "trunk_encoding": int(vals[23]),
            "header_dir_sha256": vals[24].hex(),
            "rope_dim": int(vals[25]),
            "rope_theta": float(vals[26]),
            "rms_norm_eps": float(vals[27]),
            "quant_group_size": int(vals[28]),
            "head_tier": int(vals[29]),
            "head_flags": int(vals[30]),
            "payload_sha256": vals[31].hex(),
        }
        f.seek(hdr["dir_offset"])
        raw_dir = f.read(hdr["tensor_count"] * GOSS_DESC_BYTES)
        if len(raw_dir) != hdr["tensor_count"] * GOSS_DESC_BYTES:
            raise ValueError(f"Truncated directory in {path}")
        specs: List[TensorSpec] = []
        for i in range(hdr["tensor_count"]):
            rec = raw_dir[i * GOSS_DESC_BYTES : (i + 1) * GOSS_DESC_BYTES]
            name_b, tier, flags, rows, cols, d_off, d_bytes, s_off, s_bytes, _r0, _r1 = struct.unpack(DESC_FMT, rec)
            name = name_b.split(b"\x00", 1)[0].decode("ascii")
            specs.append(
                TensorSpec(
                    name=name,
                    tier=int(tier),
                    flags=int(flags),
                    rows=int(rows),
                    cols=int(cols),
                    kind="",
                    hf_sources=(),
                    data_offset=int(d_off),
                    data_bytes=int(d_bytes),
                    scale_offset=int(s_off),
                    scale_bytes=int(s_bytes),
                )
            )
        f.seek(hdr["remap_offset"])
        raw_remap = f.read(hdr["vocab_size"] * 4)
        if len(raw_remap) != hdr["vocab_size"] * 4:
            raise ValueError(f"Truncated token_remap in {path}")
        remap = np.frombuffer(raw_remap, dtype="<u4").copy()
    return hdr, specs, remap


def is_trunk_w4_g256(sp: TensorSpec) -> bool:
    return sp.name.startswith("blk.") and sp.tier == TIER_W4_G256


def rewrite_container_metadata(
    fd: int,
    hdr: dict,
    specs: List[TensorSpec],
    remap: np.ndarray,
    format_version: int,
    trunk_encoding: int,
    rope_dim: int = 64,
    rope_theta: float = 10000000.0,
    rms_norm_eps: float = 1e-6,
    compute_payload_sha: bool = True,
) -> str:
    """Update tensor flags, v1/v2 header fields, and header_dir_sha256 in an open rw fd."""
    out_sp = next((s for s in specs if s.name == "output.weight"), None)
    if out_sp is None:
        raise ValueError("Missing output.weight descriptor")
    if format_version == GOSS_VERSION_V2:
        for s in specs:
            if is_trunk_w4_g256(s):
                if trunk_encoding == TRUNK_ENC_NL4:
                    s.flags = (s.flags & ~GOSS_FLAG_INT4_FULL_RANGE) | GOSS_FLAG_NL4_LLOYD_I8
                elif trunk_encoding == TRUNK_ENC_W4:
                    s.flags = (s.flags & ~GOSS_FLAG_NL4_LLOYD_I8) | GOSS_FLAG_INT4_FULL_RANGE
    else:
        for s in specs:
            if is_trunk_w4_g256(s):
                s.flags = (s.flags & ~GOSS_FLAG_NL4_LLOYD_I8) | GOSS_FLAG_INT4_FULL_RANGE

    payload_sha = (
        hash_fd_range(fd, hdr["payload_offset"], hdr["file_bytes"] - hdr["payload_offset"])
        if (format_version == GOSS_VERSION_V2 and compute_payload_sha)
        else (b"\x00" * 32)
    )
    layout = dict(hdr)
    layout["rope_dim"] = rope_dim if hdr.get("rope_dim", 0) == 0 else hdr["rope_dim"]
    layout["rope_theta"] = rope_theta if hdr.get("rope_theta", 0.0) == 0.0 else hdr["rope_theta"]
    layout["rms_norm_eps"] = rms_norm_eps if hdr.get("rms_norm_eps", 0.0) == 0.0 else hdr["rms_norm_eps"]
    layout["head_tier"] = out_sp.tier
    layout["head_flags"] = out_sp.flags

    hdr_bytes, dir_bytes, _remap_bytes, digest = serialize_header_and_dir(
        specs,
        layout,
        remap,
        hdr["h_block"],
        hdr["h_seed"],
        format_version=format_version,
        trunk_encoding=TRUNK_ENC_UNSPECIFIED if format_version == GOSS_VERSION_V1 else trunk_encoding,
        payload_sha256=payload_sha,
    )
    pwrite_all(fd, hdr_bytes, 0)
    pwrite_all(fd, dir_bytes, hdr["dir_offset"])
    return digest.hex()


def pack_all_tensors(
    out_path: Path,
    specs: List[TensorSpec],
    layout: dict,
    remap: np.ndarray,
    pool: ShardPool,
    h_block: int,
    h_seed: int,
    opt_clip: bool,
    row_chunk: int,
    verbose: bool,
    format_version: int = GOSS_VERSION_V2,
    compute_payload_sha: bool = True,
) -> bytes:
    hdr_bytes, dir_bytes, remap_bytes, digest = serialize_header_and_dir(
        specs,
        layout,
        remap,
        h_block,
        h_seed,
        format_version=format_version,
        trunk_encoding=TRUNK_ENC_UNSPECIFIED if format_version == GOSS_VERSION_V1 else TRUNK_ENC_W4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out_path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, layout["file_bytes"])
        pwrite_all(fd, hdr_bytes, 0)
        pwrite_all(fd, dir_bytes, layout["dir_offset"])
        pwrite_all(fd, remap_bytes, layout["remap_offset"])

        sign_cache: Dict[int, np.ndarray] = {}

        def get_signs(k_dim: int) -> np.ndarray:
            s = sign_cache.get(k_dim)
            if s is None:
                s = goss_sign_vec(k_dim, h_seed)
                sign_cache[k_dim] = s
            return s

        n_k = layout["ssm_n_group"]
        n_v = layout["ssm_dt_rank"]
        n_v_per_k = n_v // n_k
        head_v = layout["ssm_d_state"]

        t_start = time.monotonic()
        for idx, sp in enumerate(specs):
            t0 = time.monotonic()

            if sp.kind == "vocab_f16":
                row_bytes = sp.cols * 2
                for r0 in range(0, sp.rows, row_chunk):
                    r1 = min(r0 + row_chunk, sp.rows)
                    w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                    pwrite_all(fd, w.astype(np.float16).tobytes(), sp.data_offset + r0 * row_bytes)

            elif sp.kind == "vocab_w8_row":
                scales_all = np.empty((sp.rows,), dtype=np.float32)
                for r0 in range(0, sp.rows, row_chunk):
                    r1 = min(r0 + row_chunk, sp.rows)
                    w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                    q_i8, sc = quantize_w8_row_chunk(w)
                    scales_all[r0:r1] = sc
                    pwrite_all(fd, q_i8.tobytes(), sp.data_offset + r0 * sp.cols)
                pwrite_all(fd, scales_all.tobytes(), sp.scale_offset)

            elif sp.kind in ("vocab_w4_g256", "vocab_w4_g256_h1024"):
                n_grp = sp.cols // GOSS_W4_GROUP_SIZE
                scales_gm = np.empty((n_grp, sp.rows), dtype=np.float16)
                row_data_bytes = (sp.cols // 8) * 4
                signs = get_signs(sp.cols) if sp.kind == "vocab_w4_g256_h1024" else None
                for r0 in range(0, sp.rows, row_chunk):
                    r1 = min(r0 + row_chunk, sp.rows)
                    w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                    if signs is not None:
                        w *= signs[None, :]
                        fwht_block_inplace(w, h_block)
                    packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                    scales_gm[:, r0:r1] = sc.T
                    pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                pwrite_all(fd, scales_gm.tobytes(), sp.scale_offset)

            elif sp.kind == "norm_plus1":
                w = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1)
                gamma = (w + np.float32(1.0)).astype(np.float32)
                pwrite_all(fd, gamma.tobytes(), sp.data_offset)

            elif sp.kind == "f32_direct":
                w = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1).astype(np.float32)
                pwrite_all(fd, w.tobytes(), sp.data_offset)

            elif sp.kind == "gdn_ssm_a":
                a_log = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1)
                ssm_a = (-np.exp(a_log)).astype(np.float32)
                ssm_a = reorder_v_heads_rows(ssm_a, n_k, n_v_per_k, 1)
                pwrite_all(fd, ssm_a.tobytes(), sp.data_offset)

            elif sp.kind == "gdn_dt_bias":
                dt = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1).astype(np.float32)
                dt = reorder_v_heads_rows(dt, n_k, n_v_per_k, 1)
                pwrite_all(fd, dt.tobytes(), sp.data_offset)

            elif sp.kind == "gdn_conv1d":
                conv = pool.read_tensor_f32(sp.hf_sources[0]).squeeze(1).astype(np.float32)
                qk_dim = 2 * n_k * head_v
                qk = conv[:qk_dim]
                v = reorder_v_heads_rows(conv[qk_dim:], n_k, n_v_per_k, head_v)
                out_conv = np.concatenate([qk, v], axis=0).astype(np.float32)
                pwrite_all(fd, out_conv.tobytes(), sp.data_offset)

            elif sp.kind in ("linear_w4_g256", "gdn_out", "gdn_qkv_gate", "gdn_beta_alpha"):
                n_grp = sp.cols // GOSS_W4_GROUP_SIZE
                scales_gm = np.empty((n_grp, sp.rows), dtype=np.float16)
                row_data_bytes = (sp.cols // 8) * 4
                signs = get_signs(sp.cols)

                if sp.kind == "linear_w4_g256":
                    for r0 in range(0, sp.rows, row_chunk):
                        r1 = min(r0 + row_chunk, sp.rows)
                        w = pool.read_row_range_f32(sp.hf_sources[0], r0, r1)
                        w *= signs[None, :]
                        fwht_block_inplace(w, h_block)
                        packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, r0:r1] = sc.T
                        pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)

                elif sp.kind == "gdn_out":
                    for r0 in range(0, sp.rows, row_chunk):
                        r1 = min(r0 + row_chunk, sp.rows)
                        w = pool.read_row_range_f32(sp.hf_sources[0], r0, r1)
                        w = reorder_v_heads_cols(w, n_k, n_v_per_k, head_v)
                        w *= signs[None, :]
                        fwht_block_inplace(w, h_block)
                        packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, r0:r1] = sc.T
                        pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)

                elif sp.kind == "gdn_qkv_gate":
                    qkv = pool.read_tensor_f32(sp.hf_sources[0])
                    qk_dim = 2 * n_k * head_v
                    qkv[qk_dim:] = reorder_v_heads_rows(qkv[qk_dim:], n_k, n_v_per_k, head_v)
                    qkv_rows = qkv.shape[0]
                    for r0 in range(0, qkv_rows, row_chunk):
                        r1 = min(r0 + row_chunk, qkv_rows)
                        w = qkv[r0:r1].copy()
                        w *= signs[None, :]
                        fwht_block_inplace(w, h_block)
                        packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, r0:r1] = sc.T
                        pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                    del qkv

                    z = pool.read_tensor_f32(sp.hf_sources[1])
                    z = reorder_v_heads_rows(z, n_k, n_v_per_k, head_v)
                    for r0 in range(0, z.shape[0], row_chunk):
                        r1 = min(r0 + row_chunk, z.shape[0])
                        w = z[r0:r1].copy()
                        w *= signs[None, :]
                        fwht_block_inplace(w, h_block)
                        packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, qkv_rows + r0 : qkv_rows + r1] = sc.T
                        pwrite_all(fd, packed.tobytes(), sp.data_offset + (qkv_rows + r0) * row_data_bytes)
                    del z

                elif sp.kind == "gdn_beta_alpha":
                    b_w = reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[0]), n_k, n_v_per_k, 1)
                    a_w = reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[1]), n_k, n_v_per_k, 1)
                    w = np.concatenate([b_w, a_w], axis=0)
                    w *= signs[None, :]
                    fwht_block_inplace(w, h_block)
                    packed, sc = quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                    scales_gm[:, :] = sc.T
                    pwrite_all(fd, packed.tobytes(), sp.data_offset)

                pwrite_all(fd, scales_gm.tobytes(), sp.scale_offset)
            else:
                raise ValueError(f"Unhandled tensor kind: {sp.kind}")

            if verbose or (idx + 1) % 10 == 0 or (idx + 1) == len(specs):
                dt_s = time.monotonic() - t0
                rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                print(
                    f"  [{idx+1:3d}/{len(specs)}] {sp.name:<36s} {TIER_NAMES[sp.tier]:<7s} "
                    f"[{sp.rows:6d}x{sp.cols:<5d}] {dt_s:5.2f}s | peakRSS={rss_mib:6.1f} MiB",
                    flush=True,
                )

        if format_version == GOSS_VERSION_V2 and compute_payload_sha:
            payload_sha = hash_fd_range(fd, layout["payload_offset"], layout["file_bytes"] - layout["payload_offset"])
            hdr_bytes, _dir_bytes, _remap_bytes, digest = serialize_header_and_dir(
                specs,
                layout,
                remap,
                h_block,
                h_seed,
                format_version=GOSS_VERSION_V2,
                trunk_encoding=TRUNK_ENC_W4,
                payload_sha256=payload_sha,
            )
            pwrite_all(fd, hdr_bytes, 0)

        os.fsync(fd)
        total_s = time.monotonic() - t_start
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(f"Packed {len(specs)} tensors (v{format_version}) -> {out_path} ({layout['file_bytes']:,} B) in {total_s:.2f}s | peakRSS={peak_mib:.1f} MiB")
    finally:
        os.close(fd)

    return digest


def print_summary(specs: List[TensorSpec], layout: dict, digest: Optional[bytes] = None) -> None:
    by_tier_cnt: Dict[int, int] = {}
    by_tier_params: Dict[int, int] = {}
    by_tier_bytes: Dict[int, int] = {}

    linear_params = 0
    linear_bytes = 0
    gpu_params = 0
    gpu_bytes = 0
    all_params = 0

    for sp in specs:
        n_elem = sp.rows * sp.cols
        tot_b = sp.data_bytes + sp.scale_bytes
        by_tier_cnt[sp.tier] = by_tier_cnt.get(sp.tier, 0) + 1
        by_tier_params[sp.tier] = by_tier_params.get(sp.tier, 0) + n_elem
        by_tier_bytes[sp.tier] = by_tier_bytes.get(sp.tier, 0) + tot_b
        all_params += n_elem

        if (sp.flags & GOSS_FLAG_H1024_ROTATED) != 0:
            linear_params += n_elem
            linear_bytes += tot_b
        if sp.name != "token_embd.weight":
            gpu_params += n_elem
            gpu_bytes += tot_b

    lin_bpw = (linear_bytes * 8.0 / linear_params) if linear_params else 0.0
    gpu_bpw = (gpu_bytes * 8.0 / gpu_params) if gpu_params else 0.0
    file_bpw = (layout["file_bytes"] * 8.0 / all_params) if all_params else 0.0

    print("\n=== .goss Manifest Summary ===")
    print(f"  Geometry       : D={layout['d_model']}, FF={layout['d_ff']}, L={layout['n_layers']}, V={layout['vocab_size']} (from {layout['orig_vocab_size']})")
    print(f"  Tensors        : {len(specs)}")
    print(f"  Dir / Remap    : dir @ {layout['dir_offset']}, remap @ {layout['remap_offset']}, payload @ {layout['payload_offset']}")
    print(f"  SoA Regions    : data [{layout['payload_offset']:,} .. {layout['scale_region_offset']:,}), scales [{layout['scale_region_offset']:,} .. {layout['file_bytes']:,})")
    print(f"  Total File Size: {layout['file_bytes']:,} B ({layout['file_bytes'] / (1024**3):.4f} GiB)")
    print(f"  H1024 W4_G256  : {linear_params:,} params | {linear_bytes / (1024**2):.2f} MiB | {lin_bpw:.4f} bpw")
    print(f"  GPU Resident   : {gpu_params:,} params | {gpu_bytes / (1024**2):.2f} MiB | {gpu_bpw:.4f} bpw (linear + head + norms/ssm)")
    print(f"  Full File      : {all_params:,} params | {file_bpw:.4f} bpw (incl. host-RAM F16 token_embd)")
    if digest is not None:
        print(f"  Header+Dir SHA : {digest.hex()}")
    print("  Breakdown by tier:")
    for t in sorted(by_tier_cnt):
        b = by_tier_bytes[t]
        p = by_tier_params[t]
        print(f"    {TIER_NAMES[t]:<8s}: {by_tier_cnt[t]:4d} tensors | {p:14,d} params | {b / (1024**2):9.2f} MiB | {b * 8.0 / p:6.4f} bpw")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_remap(args, bf16_dir: Path, orig_vocab: int) -> np.ndarray:
    tokenizer = bf16_dir / "tokenizer.json"
    if args.gguf_vocab is not None and not tokenizer.exists():
        raise FileNotFoundError(f"tokenizer.json missing next to --src: {tokenizer}")
    remap = tr_mod.resolve_remap(
        remap_file=args.remap_file,
        remap_goss=args.remap_goss,
        gguf_vocab=args.gguf_vocab,
        tokenizer_json=tokenizer if tokenizer.exists() else None,
        orig_vocab=orig_vocab,
    )
    print(f"Loaded vocab remap: V={remap.size:,} range=[{int(remap.min())}, {int(remap.max())}]")
    return remap


def main_rtn(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="CPU-only streaming .goss v1/v2 packer (RTN mode)."
    )
    ap.add_argument("--src", "--bf16-dir", dest="src", type=Path, default=None,
                    help="Path to BF16 safetensors directory (required)")
    ap.add_argument("--out", "--output", dest="out", type=Path, default=None,
                    help="Output .goss path (required)")
    ap.add_argument("--remap-file", type=Path, default=None,
                    help="Explicit uint32 vocab remap binary (preferred)")
    ap.add_argument("--remap-goss", type=Path, default=None,
                    help="Existing .goss container to extract token_remap from")
    ap.add_argument("--gguf-vocab", type=Path, default=None,
                    help="P1G-EU GGUF used to derive the pruned vocab remap")
    ap.add_argument("--arch", type=str, default="qwen35-hybrid", help="Architecture adapter")
    ap.add_argument("--format-version", type=int, choices=(1, 2), default=2,
                    help="Container format version (default: 2)")
    ap.add_argument("--no-payload-sha", action="store_true",
                    help="Leave v2 payload_sha256 zeroed instead of hashing payload")
    ap.add_argument("--head-tier", choices=("w8_row", "w4_g256"), default="w8_row",
                    help="Quantization tier for output.weight (default: w8_row)")
    ap.add_argument("--head-h1024", action="store_true",
                    help="Right-fold H_1024 into output.weight (requires --head-tier w4_g256)")
    ap.add_argument("--h-block", type=int, default=GOSS_DEFAULT_H_BLOCK,
                    help="FWHT block size (locked: 1024)")
    ap.add_argument("--h-seed", type=int, default=GOSS_DEFAULT_H_SEED,
                    help="Deterministic Rademacher seed (default: 0)")
    ap.add_argument("--max-layers", type=int, default=None,
                    help="Limit to first N layers for quick smoke tests")
    ap.add_argument("--row-chunk", type=int, default=512,
                    help="Row chunk size for cache-hot streaming (default: 512)")
    ap.add_argument("--no-opt-clip", action="store_true",
                    help="Disable 8-point OptClip (use absmax RTN)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Verify shard mapping, vocab slice, digest and layout without writing payload")
    ap.add_argument("--manifest-out", type=Path, default=None,
                    help="Write a reproducibility manifest JSON")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.src is None or args.out is None:
        ap.error("--src and --out are required")
    if args.head_h1024 and args.head_tier != "w4_g256":
        ap.error("--head-h1024 requires --head-tier w4_g256")
    if args.h_block != GOSS_DEFAULT_H_BLOCK:
        raise ValueError(f"Locked .goss spec requires --h-block 1024, got {args.h_block}")

    from arch_qwen35 import get_adapter
    arch = get_adapter(args.arch)

    src = args.src
    with open(src / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    arch.validate_config(cfg)

    tc = cfg.get("text_config", cfg)
    total_layers = int(tc["num_hidden_layers"])
    n_layers = total_layers if args.max_layers is None else min(args.max_layers, total_layers)
    orig_vocab = int(tc["vocab_size"])

    t0 = time.monotonic()
    remap = _load_remap(args, src, orig_vocab)
    print(
        f"Vocab remap: V={len(remap):,} (range [{int(remap.min())}, {int(remap.max())}], "
        f"monotonic=True) in {time.monotonic() - t0:.2f}s"
    )

    head_tier = TIER_W8_ROW if args.head_tier == "w8_row" else TIER_W4_G256
    pool = ShardPool(src)
    try:
        specs, layout = build_tensor_manifest(
            {"text_config": tc}, len(remap), n_layers, head_tier, pool,
            head_h1024=args.head_h1024, arch=arch,
        )
        verify_source_shapes(specs, pool, layout)
        print(f"Verified all {len(specs)} source tensor mappings and shapes across BF16 shards.")

        if args.dry_run:
            _, _, _, digest = serialize_header_and_dir(
                specs,
                layout,
                remap,
                args.h_block,
                args.h_seed,
                format_version=args.format_version,
                trunk_encoding=TRUNK_ENC_UNSPECIFIED if args.format_version == 1 else TRUNK_ENC_W4,
            )
            print_summary(specs, layout, digest)
            print("\n[DRY-RUN OK] All shards, shapes, vocab slice, and 256B-aligned SoA layout verified.")
            if args.manifest_out is not None:
                _write_manifest(args, src, remap, specs, layout, digest, None)
            return 0

        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        try:
            digest = pack_all_tensors(
                out_path=tmp,
                specs=specs,
                layout=layout,
                remap=remap,
                pool=pool,
                h_block=args.h_block,
                h_seed=args.h_seed,
                opt_clip=not args.no_opt_clip,
                row_chunk=args.row_chunk,
                verbose=args.verbose,
                format_version=args.format_version,
                compute_payload_sha=not args.no_payload_sha,
            )
            os.replace(tmp, args.out)
        finally:
            if tmp.exists():
                tmp.unlink()
        print_summary(specs, layout, digest)
        _write_manifest(args, src, remap, specs, layout, digest, args.out)
    finally:
        pool.close()

    return 0


def _write_manifest(args, src: Path, remap: np.ndarray, specs, layout, digest, out_path) -> None:
    if args.manifest_out is None:
        return
    manifest = {
        "packer": "goss-pack",
        "packer_version": "2.0",
        "format_version": int(args.format_version),
        "trunk_encoding": "unspecified" if args.format_version == 1 else "w4",
        "mode": "rtn",
        "arch": args.arch,
        "source": str(src),
        "config_sha256": _sha256_file(src / "config.json"),
        "remap_sha256": hashlib.sha256(np.ascontiguousarray(remap, dtype="<u4").tobytes()).hexdigest(),
        "remap_count": int(remap.size),
        "h_block": int(args.h_block),
        "h_seed": int(args.h_seed),
        "head_tier": args.head_tier,
        "head_h1024": bool(args.head_h1024),
        "tensor_count": len(specs),
        "geometry": {
            "n_layers": int(layout["n_layers"]),
            "d_model": int(layout["d_model"]),
            "d_ff": int(layout["d_ff"]),
            "vocab_size": int(layout["vocab_size"]),
            "orig_vocab_size": int(layout["orig_vocab_size"]),
            "head_dim": int(layout["head_dim"]),
            "n_heads": int(layout["n_heads"]),
            "n_kv_heads": int(layout["n_kv_heads"]),
            "rope_dim": int(layout["rope_dim"]),
            "rope_theta": float(layout["rope_theta"]),
            "rms_norm_eps": float(layout["rms_norm_eps"]),
        },
        "output_header_dir_sha256": digest.hex() if isinstance(digest, (bytes, bytearray)) else str(digest),
        "output_file_sha256": None,
        "output_bytes": None,
        "dry_run": out_path is None,
    }
    if out_path is not None:
        manifest["output_bytes"] = out_path.stat().st_size
        manifest["output_file_sha256"] = _sha256_file(out_path)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main_rtn())
    except SystemExit:
        raise
    except (FileNotFoundError, KeyError) as e:
        print(f"[goss-pack] input error: {e}", file=sys.stderr)
        raise SystemExit(2)
    except ValueError as e:
        print(f"[goss-pack] verification error: {e}", file=sys.stderr)
        raise SystemExit(1)

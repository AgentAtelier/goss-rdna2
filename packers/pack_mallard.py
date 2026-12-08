#!/usr/bin/env python3
"""Streaming CPU-only packer for Mallard-MLA 27B (BF16) -> .goss (trunk) + .g2ml (MLA+Indexer) + W8 o_proj sidecar."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HSA_OVERRIDE_GFX_VERSION"] = ""

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

from arch_qwen35 import Qwen35Hybrid  # noqa: E402
import goss_pack as gp  # noqa: E402
import token_remap as tr_mod  # noqa: E402

G2ML_MAGIC = 0x4C4D3247  # 'G2ML'
G2ML_VERSION = 1

G2ML_FLAG_H1024_ROTATED = 1 << 0
G2ML_FLAG_KB_TRANSPOSED = 1 << 1
G2ML_FLAG_HAS_K_SCALE = 1 << 2
G2ML_FLAG_IDX_INT8 = 1 << 3
G2ML_FLAG_BLOCK_TOPK = 1 << 4

ROLE_KV_A = 0
ROLE_K_B = 1
ROLE_V_B = 2
ROLE_K_ROPE = 3
ROLE_IDX_Q = 4
ROLE_IDX_K = 5
ROLE_K_SCALE = 6

KIND_W4_G256 = 1
KIND_W8_ROW = 2
KIND_F16 = 3

G2ML_HEADER_FMT = "<15I3f16I16I2I2Q32s256s"
assert struct.calcsize(G2ML_HEADER_FMT) == 512

G2ML_DIR_FMT = "<6I5Q"
assert struct.calcsize(G2ML_DIR_FMT) == 64

G2W8_MAGIC = 0x38573247  # 'G2W8'


def _open_pool(hf_dir: Path):
    """Open either a sharded (model.safetensors.index.json) or single-file *.safetensors directory."""
    if (hf_dir / "model.safetensors.index.json").is_file():
        return gp.ShardPool(hf_dir)

    class SingleDirPool:
        def __init__(self, d: Path):
            self.bf16_dir = d
            self._shards: Dict[str, gp.SafeTensorShard] = {}
            self.weight_map: Dict[str, str] = {}
            files = sorted(d.glob("*.safetensors"))
            assert files, f"No safetensors files in {d}"
            for fp in files:
                st = gp.SafeTensorShard(fp)
                self._shards[fp.name] = st
                for k in st.header.keys():
                    if k != "__metadata__":
                        self.weight_map[k] = fp.name

        def shard_for(self, hf_name: str) -> gp.SafeTensorShard:
            return self._shards[self.weight_map[hf_name]]

        def info(self, hf_name: str):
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

    return SingleDirPool(hf_dir)


def _norm_prefix(name: str) -> str:
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model."):]
    return name


class OverlayShardPool:
    """Overlay a small delta checkpoint (converted 16 MLA+Indexer layers) onto base BF16 shards."""

    def __init__(self, base_dir: Path, delta_dir: Optional[Path] = None):
        self._base = _open_pool(base_dir)
        self._delta = _open_pool(delta_dir) if delta_dir is not None else None
        self._delta_by_norm: Dict[str, str] = {}
        self.weight_map: Dict[str, str] = dict(self._base.weight_map)
        if self._delta is not None:
            base_is_lm = any(k.startswith("model.language_model.") for k in self._base.weight_map)
            for dk, dv in self._delta.weight_map.items():
                self._delta_by_norm[_norm_prefix(dk)] = dk
                canon = dk
                if base_is_lm and dk.startswith("model.") and not dk.startswith("model.language_model."):
                    canon = "model.language_model." + dk[len("model."):]
                elif (not base_is_lm) and dk.startswith("model.language_model."):
                    canon = "model." + dk[len("model.language_model."):]
                self.weight_map[canon] = f"delta:{dv}"

    def _resolve(self, hf_name: str):
        if self._delta is not None:
            if hf_name in self._delta.weight_map:
                return self._delta, hf_name
            nk = _norm_prefix(hf_name)
            if nk in self._delta_by_norm:
                return self._delta, self._delta_by_norm[nk]
        return self._base, hf_name

    def info(self, hf_name: str):
        p, k = self._resolve(hf_name)
        return p.info(k)

    def read_tensor_f32(self, hf_name: str) -> np.ndarray:
        p, k = self._resolve(hf_name)
        return p.read_tensor_f32(k)

    def read_row_range_f32(self, hf_name: str, r0: int, r1: int) -> np.ndarray:
        p, k = self._resolve(hf_name)
        return p.read_row_range_f32(k, r0, r1)

    def read_indexed_rows_f32(self, hf_name: str, row_indices: np.ndarray) -> np.ndarray:
        p, k = self._resolve(hf_name)
        return p.read_indexed_rows_f32(k, row_indices)

    def close(self) -> None:
        if self._delta is not None:
            self._delta.close()
        self._base.close()


class MallardArch:
    """Adapter supporting either `model.layers.` or `model.language_model.layers.`."""

    def __init__(self, weight_map: Dict[str, str]):
        if "model.embed_tokens.weight" in weight_map:
            self.prefix = "model"
            self.embed_name = "model.embed_tokens.weight"
            self.final_norm_name = "model.norm.weight"
            self.lm_head_name = "lm_head.weight"
        elif "model.language_model.embed_tokens.weight" in weight_map:
            self.prefix = "model.language_model"
            self.embed_name = "model.language_model.embed_tokens.weight"
            self.final_norm_name = "model.language_model.norm.weight"
            self.lm_head_name = "lm_head.weight"
        else:
            raise KeyError("Cannot detect embed_tokens.weight prefix in weight_map")

    def layer_prefix(self, il: int) -> str:
        return f"{self.prefix}.layers.{il}"


def load_mallard_text_config(hf_dir: Path, delta_dir: Optional[Path] = None) -> tuple[dict, dict]:
    raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tc = dict(raw["text_config"]) if "text_config" in raw else dict(raw)
    if delta_dir is not None and (delta_dir / "config.json").is_file():
        d_raw = json.loads((delta_dir / "config.json").read_text(encoding="utf-8"))
        d_tc = dict(d_raw["text_config"]) if "text_config" in d_raw else dict(d_raw)
        tc.update(d_tc)
    return raw, tc


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30)) if sig > 0.0 else 99.0


def build_mallard_goss_trunk(
    hf_dir: Path,
    out_goss: Path,
    remap: np.ndarray,
    head_tier: int,
    head_h1024: bool,
    opt_clip: bool,
    row_chunk: int,
    delta_dir: Optional[Path] = None,
    format_version: int = gp.GOSS_VERSION_V2,
    compute_payload_sha: bool = True,
) -> None:
    _raw_cfg, tc = load_mallard_text_config(hf_dir, delta_dir)
    pool = OverlayShardPool(hf_dir, delta_dir)
    try:
        arch = MallardArch(pool.weight_map)
        n_layers = int(tc["num_hidden_layers"])
        vocab_size = int(len(remap))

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
        rope_dim, rope_theta, rms_norm_eps = Qwen35Hybrid.extract_rope_and_norm({"text_config": tc})

        q_dim_gdn = ssm_n_group * ssm_d_state
        v_dim_gdn = ssm_dt_rank * ssm_d_state
        conv_dim = 2 * q_dim_gdn + v_dim_gdn
        qkvz_rows = conv_dim + v_dim_gdn
        w4_rot_flags = gp.GOSS_FLAG_H1024_ROTATED | gp.GOSS_FLAG_SCALE_GROUP_MAJOR | gp.GOSS_FLAG_INT4_FULL_RANGE

        specs: List[gp.TensorSpec] = []

        def add(name: str, tier: int, flags: int, rows: int, cols: int, kind: str, hf_sources: Tuple[str, ...]):
            for src in hf_sources:
                if src not in pool.weight_map:
                    raise KeyError(f"Missing BF16 tensor in index: {src}")
            specs.append(gp.TensorSpec(name=name, tier=tier, flags=flags, rows=rows, cols=cols, kind=kind, hf_sources=hf_sources))

        add("token_embd.weight", gp.TIER_F16, gp.GOSS_FLAG_VOCAB_SLICED, vocab_size, d_model, "vocab_f16", (arch.embed_name,))

        for il in range(n_layers):
            p = arch.layer_prefix(il)
            is_linear = layer_types[il] == "linear_attention"
            add(f"blk.{il}.attn_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1", (f"{p}.input_layernorm.weight",))

            if is_linear:
                add(f"blk.{il}.attn_qkv_gate.weight", gp.TIER_W4_G256, w4_rot_flags | gp.GOSS_FLAG_GDN_V_TILED, qkvz_rows, d_model, "gdn_qkv_gate",
                    (f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight"))
                add(f"blk.{il}.ssm_beta_alpha.weight", gp.TIER_W4_G256, w4_rot_flags | gp.GOSS_FLAG_GDN_V_TILED, 2 * ssm_dt_rank, d_model, "gdn_beta_alpha",
                    (f"{p}.linear_attn.in_proj_b.weight", f"{p}.linear_attn.in_proj_a.weight"))
                add(f"blk.{il}.ssm_conv1d.weight", gp.TIER_F32, gp.GOSS_FLAG_GDN_V_TILED, conv_dim, ssm_d_conv, "gdn_conv1d", (f"{p}.linear_attn.conv1d.weight",))
                add(f"blk.{il}.ssm_a", gp.TIER_F32, gp.GOSS_FLAG_GDN_V_TILED, ssm_dt_rank, 1, "gdn_ssm_a", (f"{p}.linear_attn.A_log",))
                add(f"blk.{il}.ssm_dt.bias", gp.TIER_F32, gp.GOSS_FLAG_GDN_V_TILED, ssm_dt_rank, 1, "gdn_dt_bias", (f"{p}.linear_attn.dt_bias",))
                add(f"blk.{il}.ssm_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NONE, ssm_d_state, 1, "f32_direct", (f"{p}.linear_attn.norm.weight",))
                add(f"blk.{il}.ssm_out.weight", gp.TIER_W4_G256, w4_rot_flags | gp.GOSS_FLAG_GDN_V_TILED, d_model, v_dim_gdn, "gdn_out", (f"{p}.linear_attn.out_proj.weight",))
            else:
                add(f"blk.{il}.attn_q.weight", gp.TIER_W4_G256, w4_rot_flags, n_heads * head_dim * 2, d_model, "linear_w4_g256", (f"{p}.self_attn.q_proj.weight",))
                add(f"blk.{il}.attn_k.weight", gp.TIER_W4_G256, w4_rot_flags, n_kv_heads * head_dim, d_model, "linear_w4_g256", (f"{p}.self_attn.k_scale_proj.weight",))
                specs.append(gp.TensorSpec(
                    name=f"blk.{il}.attn_v.weight", tier=gp.TIER_W4_G256, flags=w4_rot_flags,
                    rows=n_kv_heads * head_dim, cols=d_model, kind="zeros_w4_g256", hf_sources=(),
                ))
                add(f"blk.{il}.attn_output.weight", gp.TIER_W4_G256, w4_rot_flags, d_model, n_heads * head_dim, "linear_w4_g256", (f"{p}.self_attn.o_proj.weight",))
                add(f"blk.{il}.attn_q_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NORM_PLUS_ONE, head_dim, 1, "norm_plus1", (f"{p}.self_attn.q_norm.weight",))
                add(f"blk.{il}.attn_k_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NORM_PLUS_ONE, head_dim, 1, "norm_plus1", (f"{p}.self_attn.k_norm.weight",))

            add(f"blk.{il}.post_attention_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1", (f"{p}.post_attention_layernorm.weight",))
            add(f"blk.{il}.ffn_gate.weight", gp.TIER_W4_G256, w4_rot_flags, d_ff, d_model, "linear_w4_g256", (f"{p}.mlp.gate_proj.weight",))
            add(f"blk.{il}.ffn_up.weight", gp.TIER_W4_G256, w4_rot_flags, d_ff, d_model, "linear_w4_g256", (f"{p}.mlp.up_proj.weight",))
            add(f"blk.{il}.ffn_down.weight", gp.TIER_W4_G256, w4_rot_flags, d_model, d_ff, "linear_w4_g256", (f"{p}.mlp.down_proj.weight",))

        add("output_norm.weight", gp.TIER_F32, gp.GOSS_FLAG_NORM_PLUS_ONE, d_model, 1, "norm_plus1", (arch.final_norm_name,))
        if head_tier == gp.TIER_W8_ROW:
            head_flags = gp.GOSS_FLAG_VOCAB_SLICED
            head_kind = "vocab_w8_row"
        elif head_h1024:
            head_flags = gp.GOSS_FLAG_VOCAB_SLICED | gp.GOSS_FLAG_H1024_ROTATED | gp.GOSS_FLAG_SCALE_GROUP_MAJOR | gp.GOSS_FLAG_INT4_FULL_RANGE
            head_kind = "vocab_w4_g256_h1024"
        else:
            head_flags = gp.GOSS_FLAG_VOCAB_SLICED | gp.GOSS_FLAG_SCALE_GROUP_MAJOR | gp.GOSS_FLAG_INT4_FULL_RANGE
            head_kind = "vocab_w4_g256"
        add("output.weight", head_tier, head_flags, vocab_size, d_model, head_kind, (arch.lm_head_name,))

        dir_offset = gp.GOSS_HEADER_BYTES
        remap_offset = gp.align_up(dir_offset + len(specs) * gp.GOSS_DESC_BYTES, gp.GOSS_PAYLOAD_ALIGN)
        payload_offset = gp.align_up(remap_offset + vocab_size * 4, gp.GOSS_PAYLOAD_ALIGN)
        cur = payload_offset
        for sp in specs:
            sp.data_bytes = gp.expected_data_bytes(sp.tier, sp.rows, sp.cols)
            sp.scale_bytes = gp.expected_scale_bytes(sp.tier, sp.rows, sp.cols)
            sp.data_offset = cur
            cur = gp.align_up(cur + sp.data_bytes, gp.GOSS_PAYLOAD_ALIGN)
        scale_region_offset = cur
        for sp in specs:
            if sp.scale_bytes > 0:
                sp.scale_offset = cur
                cur = gp.align_up(cur + sp.scale_bytes, gp.GOSS_PAYLOAD_ALIGN)
            else:
                sp.scale_offset = 0
        file_bytes = cur

        layout = {
            "d_model": d_model, "d_ff": d_ff, "n_layers": n_layers, "vocab_size": vocab_size,
            "orig_vocab_size": int(tc["vocab_size"]), "full_attn_interval": full_interval,
            "ssm_d_state": ssm_d_state, "ssm_n_group": ssm_n_group, "ssm_dt_rank": ssm_dt_rank,
            "ssm_d_conv": ssm_d_conv, "head_dim": head_dim, "n_heads": n_heads, "n_kv_heads": n_kv_heads,
            "rope_dim": rope_dim, "rope_theta": rope_theta, "rms_norm_eps": rms_norm_eps,
            "head_tier": head_tier, "head_flags": head_flags,
            "dir_offset": dir_offset, "remap_offset": remap_offset, "payload_offset": payload_offset,
            "scale_region_offset": scale_region_offset, "file_bytes": file_bytes,
        }

        real_specs = [sp for sp in specs if sp.kind != "zeros_w4_g256"]
        gp.verify_source_shapes(real_specs, pool, layout)

        trunk_enc = gp.TRUNK_ENC_UNSPECIFIED if format_version == gp.GOSS_VERSION_V1 else gp.TRUNK_ENC_W4
        hdr_bytes, dir_bytes, remap_bytes, _digest = gp.serialize_header_and_dir(
            specs, layout, remap, gp.GOSS_DEFAULT_H_BLOCK, gp.GOSS_DEFAULT_H_SEED,
            format_version=format_version, trunk_encoding=trunk_enc,
        )

        out_goss.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_goss.with_suffix(".tmp")
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, layout["file_bytes"])
            gp.pwrite_all(fd, hdr_bytes, 0)
            gp.pwrite_all(fd, dir_bytes, layout["dir_offset"])
            gp.pwrite_all(fd, remap_bytes, layout["remap_offset"])

            sign_cache: Dict[int, np.ndarray] = {}

            def get_signs(k_dim: int) -> np.ndarray:
                if k_dim not in sign_cache:
                    sign_cache[k_dim] = gp.goss_sign_vec(k_dim, gp.GOSS_DEFAULT_H_SEED)
                return sign_cache[k_dim]

            n_k = layout["ssm_n_group"]
            n_v = layout["ssm_dt_rank"]
            n_v_per_k = n_v // n_k
            head_v = layout["ssm_d_state"]

            t_start = time.monotonic()
            for idx, sp in enumerate(specs):
                if sp.kind == "zeros_w4_g256":
                    continue
                elif sp.kind == "vocab_f16":
                    row_bytes = sp.cols * 2
                    for r0 in range(0, sp.rows, row_chunk):
                        r1 = min(r0 + row_chunk, sp.rows)
                        w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                        gp.pwrite_all(fd, w.astype(np.float16).tobytes(), sp.data_offset + r0 * row_bytes)
                elif sp.kind == "vocab_w8_row":
                    scales_all = np.empty((sp.rows,), dtype=np.float32)
                    for r0 in range(0, sp.rows, row_chunk):
                        r1 = min(r0 + row_chunk, sp.rows)
                        w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                        q_i8, sc = gp.quantize_w8_row_chunk(w)
                        scales_all[r0:r1] = sc
                        gp.pwrite_all(fd, q_i8.tobytes(), sp.data_offset + r0 * sp.cols)
                    gp.pwrite_all(fd, scales_all.tobytes(), sp.scale_offset)
                elif sp.kind in ("vocab_w4_g256", "vocab_w4_g256_h1024"):
                    n_grp = sp.cols // gp.GOSS_W4_GROUP_SIZE
                    scales_gm = np.empty((n_grp, sp.rows), dtype=np.float16)
                    row_data_bytes = (sp.cols // 8) * 4
                    signs = get_signs(sp.cols) if sp.kind == "vocab_w4_g256_h1024" else None
                    for r0 in range(0, sp.rows, row_chunk):
                        r1 = min(r0 + row_chunk, sp.rows)
                        w = pool.read_indexed_rows_f32(sp.hf_sources[0], remap[r0:r1])
                        if signs is not None:
                            w *= signs[None, :]
                            gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                        packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, r0:r1] = sc.T
                        gp.pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                    gp.pwrite_all(fd, scales_gm.tobytes(), sp.scale_offset)
                elif sp.kind == "norm_plus1":
                    w = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1)
                    gp.pwrite_all(fd, (w + np.float32(1.0)).astype(np.float32).tobytes(), sp.data_offset)
                elif sp.kind == "f32_direct":
                    w = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1).astype(np.float32)
                    gp.pwrite_all(fd, w.tobytes(), sp.data_offset)
                elif sp.kind == "gdn_ssm_a":
                    a_log = pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1)
                    ssm_a = gp.reorder_v_heads_rows((-np.exp(a_log)).astype(np.float32), n_k, n_v_per_k, 1)
                    gp.pwrite_all(fd, ssm_a.tobytes(), sp.data_offset)
                elif sp.kind == "gdn_dt_bias":
                    dt = gp.reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[0]).reshape(-1).astype(np.float32), n_k, n_v_per_k, 1)
                    gp.pwrite_all(fd, dt.tobytes(), sp.data_offset)
                elif sp.kind == "gdn_conv1d":
                    conv = pool.read_tensor_f32(sp.hf_sources[0]).squeeze(1).astype(np.float32)
                    qk_dim = 2 * n_k * head_v
                    v = gp.reorder_v_heads_rows(conv[qk_dim:], n_k, n_v_per_k, head_v)
                    gp.pwrite_all(fd, np.concatenate([conv[:qk_dim], v], axis=0).astype(np.float32).tobytes(), sp.data_offset)
                elif sp.kind in ("linear_w4_g256", "gdn_out", "gdn_qkv_gate", "gdn_beta_alpha"):
                    n_grp = sp.cols // gp.GOSS_W4_GROUP_SIZE
                    scales_gm = np.empty((n_grp, sp.rows), dtype=np.float16)
                    row_data_bytes = (sp.cols // 8) * 4
                    signs = get_signs(sp.cols)
                    if sp.kind == "linear_w4_g256":
                        for r0 in range(0, sp.rows, row_chunk):
                            r1 = min(r0 + row_chunk, sp.rows)
                            w = pool.read_row_range_f32(sp.hf_sources[0], r0, r1)
                            w *= signs[None, :]
                            gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                            packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                            scales_gm[:, r0:r1] = sc.T
                            gp.pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                    elif sp.kind == "gdn_out":
                        for r0 in range(0, sp.rows, row_chunk):
                            r1 = min(r0 + row_chunk, sp.rows)
                            w = gp.reorder_v_heads_cols(pool.read_row_range_f32(sp.hf_sources[0], r0, r1), n_k, n_v_per_k, head_v)
                            w *= signs[None, :]
                            gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                            packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                            scales_gm[:, r0:r1] = sc.T
                            gp.pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                    elif sp.kind == "gdn_qkv_gate":
                        qkv = pool.read_tensor_f32(sp.hf_sources[0])
                        qk_dim = 2 * n_k * head_v
                        qkv[qk_dim:] = gp.reorder_v_heads_rows(qkv[qk_dim:], n_k, n_v_per_k, head_v)
                        qkv_rows = qkv.shape[0]
                        for r0 in range(0, qkv_rows, row_chunk):
                            r1 = min(r0 + row_chunk, qkv_rows)
                            w = qkv[r0:r1].copy()
                            w *= signs[None, :]
                            gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                            packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                            scales_gm[:, r0:r1] = sc.T
                            gp.pwrite_all(fd, packed.tobytes(), sp.data_offset + r0 * row_data_bytes)
                        del qkv
                        z = gp.reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[1]), n_k, n_v_per_k, head_v)
                        for r0 in range(0, z.shape[0], row_chunk):
                            r1 = min(r0 + row_chunk, z.shape[0])
                            w = z[r0:r1].copy()
                            w *= signs[None, :]
                            gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                            packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                            scales_gm[:, qkv_rows + r0 : qkv_rows + r1] = sc.T
                            gp.pwrite_all(fd, packed.tobytes(), sp.data_offset + (qkv_rows + r0) * row_data_bytes)
                        del z
                    elif sp.kind == "gdn_beta_alpha":
                        b_w = gp.reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[0]), n_k, n_v_per_k, 1)
                        a_w = gp.reorder_v_heads_rows(pool.read_tensor_f32(sp.hf_sources[1]), n_k, n_v_per_k, 1)
                        w = np.concatenate([b_w, a_w], axis=0)
                        w *= signs[None, :]
                        gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                        packed, sc = gp.quantize_w4_g256_chunk(w, opt_clip=opt_clip)
                        scales_gm[:, :] = sc.T
                        gp.pwrite_all(fd, packed.tobytes(), sp.data_offset)
                    gp.pwrite_all(fd, scales_gm.tobytes(), sp.scale_offset)

                if (idx + 1) % 50 == 0 or (idx + 1) == len(specs):
                    print(f"  [.goss] {idx+1:3d}/{len(specs)} ({time.monotonic()-t_start:.1f}s)", flush=True)

            if format_version == gp.GOSS_VERSION_V2 and compute_payload_sha:
                payload_sha = gp.hash_fd_range(fd, layout["payload_offset"], layout["file_bytes"] - layout["payload_offset"])
                hdr_bytes, _db, _rb, _dig = gp.serialize_header_and_dir(
                    specs, layout, remap, gp.GOSS_DEFAULT_H_BLOCK, gp.GOSS_DEFAULT_H_SEED,
                    format_version=gp.GOSS_VERSION_V2, trunk_encoding=gp.TRUNK_ENC_W4,
                    payload_sha256=payload_sha,
                )
                gp.pwrite_all(fd, hdr_bytes, 0)
            os.fsync(fd)
        finally:
            os.close(fd)
        tmp_path.replace(out_goss)
        print(f"[PASS] Wrote .goss trunk (v{format_version}): {out_goss} ({out_goss.stat().st_size / (1024*1024):.2f} MiB)")
    finally:
        pool.close()


def build_mallard_g2ml(
    hf_dir: Path,
    out_g2ml: Path,
    mallard_tier: str = "w8_row",
    include_k_scale: bool = True,
    delta_dir: Optional[Path] = None,
    idx_int8: Optional[bool] = None,
    block_topk: Optional[int] = None,
) -> None:
    _raw_cfg, tc = load_mallard_text_config(hf_dir, delta_dir)
    pool = OverlayShardPool(hf_dir, delta_dir)
    try:
        arch = MallardArch(pool.weight_map)
        d_model = int(tc["hidden_size"])
        n_heads = int(tc["num_attention_heads"])
        n_kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        rope_dim = int(tc["mla_rope_dim"])
        nope_dim = head_dim - rope_dim
        idx_n_heads = int(tc["index_n_heads"])
        idx_head_dim = int(tc["index_head_dim"])
        idx_rope_dim = int(tc["index_rope_dim"])
        idx_topk = int(tc["index_topk"])
        idx_head_w = float(tc["index_head_weight"])
        rp = tc.get("rope_parameters", {})
        rope_theta = float(rp.get("rope_theta", 1e7))
        rms_eps = float(tc.get("rms_norm_eps", 1e-6))

        ranks_map = tc["mla_kv_ranks"]
        gqa_layers = [il for il, lt in enumerate(tc["layer_types"]) if lt == "full_attention"]
        assert len(gqa_layers) == 16, f"Expected 16 GQA layers, got {len(gqa_layers)}"
        ranks = [int(ranks_map[str(il)]) for il in gqa_layers]

        use_w4 = (mallard_tier == "w4_g256")
        lin_kind = KIND_W4_G256 if use_w4 else KIND_W8_ROW
        signs_d = gp.goss_sign_vec(d_model, gp.GOSS_DEFAULT_H_SEED)

        use_idx_i8 = bool(tc.get("mla_idx_int8", False)) if idx_int8 is None else bool(idx_int8)
        eff_blk = int(tc.get("mla_prefill_block_topk", 1)) if block_topk is None else int(block_topk)
        flags = G2ML_FLAG_H1024_ROTATED | G2ML_FLAG_KB_TRANSPOSED
        if include_k_scale:
            flags |= G2ML_FLAG_HAS_K_SCALE
        if use_idx_i8:
            flags |= G2ML_FLAG_IDX_INT8
        if eff_blk >= 8:
            flags |= G2ML_FLAG_BLOCK_TOPK

        entries_meta: List[Tuple[int, int, int, int, int, int, bytes, bytes]] = []
        sqnrs: List[float] = []

        def pack_linear(layer_idx: int, role: int, w_f32: np.ndarray) -> None:
            rows, cols = w_f32.shape
            assert cols == d_model
            w_rot = w_f32.copy()
            w_rot *= signs_d[None, :]
            gp.fwht_block_inplace(w_rot, gp.GOSS_DEFAULT_H_BLOCK)
            if use_w4:
                packed, sc = gp.quantize_w4_g256_chunk(w_rot, opt_clip=True)
                u = packed.astype(np.uint32)
                nib = np.stack([(u >> (4 * j)) & 0xF for j in range(8)], axis=-1).reshape(rows, cols).astype(np.int8)
                nib = np.where(nib >= 8, nib - 16, nib).astype(np.float32)
                sc_exp = np.repeat(sc.astype(np.float32), 256, axis=1)
                sqnrs.append(sqnr_db(w_rot, nib * sc_exp))
                d_bytes = packed.tobytes()
                s_bytes = np.ascontiguousarray(sc.T, dtype="<f2").tobytes()
                tflags = gp.GOSS_FLAG_H1024_ROTATED | gp.GOSS_FLAG_SCALE_GROUP_MAJOR | gp.GOSS_FLAG_INT4_FULL_RANGE
            else:
                q_i8, sc = gp.quantize_w8_row_chunk(w_rot)
                sqnrs.append(sqnr_db(w_rot, q_i8.astype(np.float32) * sc[:, None]))
                d_bytes = q_i8.tobytes()
                s_bytes = sc.astype("<f4").tobytes()
                tflags = gp.GOSS_FLAG_H1024_ROTATED
            entries_meta.append((layer_idx, role, lin_kind, tflags, rows, cols, d_bytes, s_bytes))

        for g, il in enumerate(gqa_layers):
            p = f"{arch.layer_prefix(il)}.self_attn"
            r = ranks[g]

            w_kva = pool.read_tensor_f32(f"{p}.kv_a_proj.weight")
            assert w_kva.shape == (r, d_model)
            pack_linear(g, ROLE_KV_A, w_kva)

            w_kb = pool.read_tensor_f32(f"{p}.k_b_proj.weight")
            assert w_kb.shape == (n_kv_heads, nope_dim, r)
            w_kb_t = np.ascontiguousarray(np.transpose(w_kb, (0, 2, 1)).reshape(n_kv_heads * r, nope_dim), dtype="<f2")
            entries_meta.append((g, ROLE_K_B, KIND_F16, G2ML_FLAG_KB_TRANSPOSED, n_kv_heads * r, nope_dim, w_kb_t.tobytes(), b""))

            w_vb = pool.read_tensor_f32(f"{p}.v_b_proj.weight")
            assert w_vb.shape == (n_kv_heads, head_dim, r)
            w_vb_f16 = np.ascontiguousarray(w_vb.reshape(n_kv_heads * head_dim, r), dtype="<f2")
            entries_meta.append((g, ROLE_V_B, KIND_F16, 0, n_kv_heads * head_dim, r, w_vb_f16.tobytes(), b""))

            w_kr = pool.read_tensor_f32(f"{p}.k_rope_proj.weight").reshape(n_kv_heads * rope_dim, d_model)
            pack_linear(g, ROLE_K_ROPE, w_kr)

            w_iq = pool.read_tensor_f32(f"{p}.indexer.q_proj.weight")
            assert w_iq.shape == (idx_n_heads * idx_head_dim, d_model)
            pack_linear(g, ROLE_IDX_Q, w_iq)

            w_ik = pool.read_tensor_f32(f"{p}.indexer.k_proj.weight")
            assert w_ik.shape == (idx_head_dim, d_model)
            pack_linear(g, ROLE_IDX_K, w_ik)

            if include_k_scale:
                w_ks = pool.read_tensor_f32(f"{p}.k_scale_proj.weight")
                assert w_ks.shape == (n_kv_heads * head_dim, d_model)
                pack_linear(g, ROLE_K_SCALE, w_ks)

            print(f"  [.g2ml] GQA {g:2d} (L{il:02d}, r={r:4d}): min_SQNR={min(sqnrs[-5:]):.2f} dB", flush=True)

        dir_offset = 512
        payload_offset = gp.align_up(dir_offset + len(entries_meta) * 64, 256)
        cur = payload_offset
        dir_chunks = []
        payload_spans = []
        for layer_idx, role, kind, tflags, rows, cols, d_bytes, s_bytes in entries_meta:
            d_off = cur
            cur = gp.align_up(cur + len(d_bytes), 256)
            if len(s_bytes) > 0:
                s_off = cur
                cur = gp.align_up(cur + len(s_bytes), 256)
            else:
                s_off = 0
            dir_chunks.append(struct.pack(
                G2ML_DIR_FMT,
                layer_idx, role, kind, tflags, rows, cols,
                d_off, len(d_bytes), s_off, len(s_bytes), 0
            ))
            payload_spans.append((d_off, d_bytes, s_off, s_bytes))
        file_bytes = cur
        dir_bytes = b"".join(dir_chunks)
        dir_sha256 = hashlib.sha256(dir_bytes).digest()

        hdr = struct.pack(
            G2ML_HEADER_FMT,
            G2ML_MAGIC, G2ML_VERSION, flags, 16, d_model, n_heads, n_kv_heads, head_dim,
            rope_dim, nope_dim, idx_n_heads, idx_head_dim, idx_rope_dim, idx_topk,
            gp.GOSS_DEFAULT_H_SEED, idx_head_w, rope_theta, rms_eps,
            *ranks, *gqa_layers,
            len(entries_meta), dir_offset, payload_offset, file_bytes,
            dir_sha256, b"\x00" * 256,
        )
        assert len(hdr) == 512

        out_g2ml.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_g2ml.with_suffix(".tmp")
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, file_bytes)
            gp.pwrite_all(fd, hdr, 0)
            gp.pwrite_all(fd, dir_bytes, dir_offset)
            for d_off, d_bytes, s_off, s_bytes in payload_spans:
                gp.pwrite_all(fd, d_bytes, d_off)
                if len(s_bytes) > 0:
                    gp.pwrite_all(fd, s_bytes, s_off)
            os.fsync(fd)
        finally:
            os.close(fd)
        tmp_path.replace(out_g2ml)
        print(
            f"[PASS] Wrote .g2ml: {out_g2ml} ({file_bytes / (1024*1024):.2f} MiB, "
            f"tier={mallard_tier}, min_SQNR={min(sqnrs):.2f} dB)"
        )
    finally:
        pool.close()


def build_w8_out_sidecar(hf_dir: Path, out_sidecar: Path, delta_dir: Optional[Path] = None) -> None:
    _raw_cfg, tc = load_mallard_text_config(hf_dir, delta_dir)
    pool = OverlayShardPool(hf_dir, delta_dir)
    try:
        arch = MallardArch(pool.weight_map)
        gqa_layers = [il for il, lt in enumerate(tc["layer_types"]) if lt == "full_attention"]
        signs = gp.goss_sign_vec(6144, gp.GOSS_DEFAULT_H_SEED)

        k_w_bytes = 1024 * 5120
        k_d_bytes = 1024 * 4
        v_w_bytes = 1024 * 5120
        v_d_bytes = 1024 * 4
        o_w_bytes = 5120 * 6144
        o_d_bytes = 5120 * 4

        off_k_w = 0
        off_k_d = gp.align_up(off_k_w + k_w_bytes, 256)
        off_v_w = gp.align_up(off_k_d + k_d_bytes, 256)
        off_v_d = gp.align_up(off_v_w + v_w_bytes, 256)
        off_o_w = gp.align_up(off_v_d + v_d_bytes, 256)
        off_o_d = gp.align_up(off_o_w + o_w_bytes, 256)
        block_bytes = gp.align_up(off_o_d + o_d_bytes, 256)

        hdr = struct.pack(
            "<16I",
            G2W8_MAGIC, 1, 16, 0,
            block_bytes, off_k_w, off_k_d, off_v_w, off_v_d, off_o_w, off_o_d,
            1024, 5120, 5120, 6144, 0,
        )
        hdr_pad = hdr + b"\x00" * (256 - len(hdr))
        out_sidecar.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_sidecar.with_suffix(".tmp")
        sqnrs = []
        with open(tmp_path, "wb") as f:
            f.write(hdr_pad)
            for _g, il in enumerate(gqa_layers):
                buf = bytearray(block_bytes)
                w = pool.read_tensor_f32(f"{arch.layer_prefix(il)}.self_attn.o_proj.weight")
                assert w.shape == (5120, 6144)
                w *= signs[None, :]
                gp.fwht_block_inplace(w, gp.GOSS_DEFAULT_H_BLOCK)
                q_i8, sc = gp.quantize_w8_row_chunk(w)
                sqnrs.append(sqnr_db(w, q_i8.astype(np.float32) * sc[:, None]))
                qb = q_i8.tobytes()
                db = sc.astype("<f4").tobytes()
                buf[off_o_w : off_o_w + len(qb)] = qb
                buf[off_o_d : off_o_d + len(db)] = db
                f.write(buf)
        tmp_path.replace(out_sidecar)
        print(f"[PASS] Wrote W8_ROW o_proj sidecar: {out_sidecar} ({out_sidecar.stat().st_size / (1024*1024):.2f} MiB, min_SQNR={min(sqnrs):.2f} dB)")
    finally:
        pool.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack Mallard MLA trunk (.goss), .g2ml, and W8 o_proj sidecar (CPU-only).")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--delta-dir", type=Path, default=None,
                    help="Optional delta dir with converted MLA/Indexer/attn weights overriding --input")
    ap.add_argument("--skip-goss", action="store_true",
                    help="Skip writing .goss trunk and pack only .g2ml (+ optional W8 o_proj sidecar)")
    ap.add_argument("--out-goss", type=Path, default=None)
    ap.add_argument("--out-g2ml", type=Path, required=True)
    ap.add_argument("--remap-file", type=Path, default=None, help="Standalone uint32 token_remap file (preferred)")
    ap.add_argument("--remap-goss", type=Path, default=None, help="Fallback .goss container to extract token_remap from")
    ap.add_argument("--format-version", type=int, choices=(1, 2), default=2,
                    help="Trunk .goss format version (default: 2)")
    ap.add_argument("--no-payload-sha", action="store_true", help="Leave v2 payload_sha256 zeroed")
    ap.add_argument("--head-tier", choices=["w4_g256", "w8_row"], default="w4_g256")
    ap.add_argument("--head-h1024", action="store_true", default=True)
    ap.add_argument("--no-head-h1024", dest="head_h1024", action="store_false")
    ap.add_argument("--mallard-tier", choices=["w8_row", "w4_g256"], default="w8_row")
    ap.add_argument("--w8-out-sidecar", type=Path, default=None)
    ap.add_argument("--idx-int8", action="store_true", default=None,
                    help="Set kG2mlFlagIdxInt8 (default: auto from config mla_idx_int8)")
    ap.add_argument("--no-idx-int8", dest="idx_int8", action="store_false")
    ap.add_argument("--block-topk", type=int, choices=[1, 8], default=None,
                    help="Prefill top-K query block size (8 sets kG2mlFlagBlockTopk; default: auto from config)")
    ap.add_argument("--row-chunk", type=int, default=4096)
    ap.add_argument("--no-optclip", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_goss:
        if args.out_goss is None:
            ap.error("--out-goss is required unless --skip-goss is set")
        remap = tr_mod.resolve_remap(
            remap_file=args.remap_file,
            remap_goss=args.remap_goss,
            expected_sha256=tr_mod.P1G_EU_REMAP_SHA256,
        )
        head_tier = gp.TIER_W4_G256 if args.head_tier == "w4_g256" else gp.TIER_W8_ROW
        build_mallard_goss_trunk(
            args.input, args.out_goss, remap, head_tier, args.head_h1024 and (head_tier == gp.TIER_W4_G256),
            opt_clip=not args.no_optclip, row_chunk=args.row_chunk, delta_dir=args.delta_dir,
            format_version=args.format_version, compute_payload_sha=not args.no_payload_sha,
        )
    build_mallard_g2ml(
        args.input, args.out_g2ml, mallard_tier=args.mallard_tier, delta_dir=args.delta_dir,
        idx_int8=args.idx_int8, block_topk=args.block_topk,
    )
    if args.w8_out_sidecar is not None:
        build_w8_out_sidecar(args.input, args.w8_out_sidecar, delta_dir=args.delta_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

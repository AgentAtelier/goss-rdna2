#!/usr/bin/env python3
"""Pack DFlash2 / DMTP (HF BF16 or GGUF Q4_0) into G2DM v1 binary (CPU-only, 0 GPU)."""
from __future__ import annotations

import argparse
import json
import math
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
import token_remap as tr_mod  # noqa: E402

MAGIC = 0x4D443247  # 'G2DM'
VERSION = 1

FLAG_CONV = 1 << 0
FLAG_SELECTOR = 1 << 1
FLAG_T1_RESIDUAL = 1 << 2
FLAG_NARROW_PROJ = 1 << 3

KIND_W4_G256 = 1
KIND_F32 = 2
KIND_F16 = 3


def align256(n: int) -> int:
    return (n + 255) & ~255


def quantize_pack_w4_g256(w: np.ndarray) -> tuple[bytes, bytes, float]:
    """Quantize [M, K] FP32 weight -> (packed_i32 [M, K/8], scales_gm_f16 [K/256, M], sqnr_db)."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    m_dim, k_dim = wf.shape
    assert k_dim % 256 == 0, f"K={k_dim} must be divisible by 256"
    n_grp = k_dim // 256

    packed_all = np.empty((m_dim, k_dim // 8), dtype="<i4")
    scales_rm = np.empty((m_dim, n_grp), dtype="<f2")
    sig_total = 0.0
    err_total = 0.0

    chunk_rows = 2048
    for r0 in range(0, m_dim, chunk_rows):
        r1 = min(m_dim, r0 + chunk_rows)
        wc = wf[r0:r1]
        packed, s16 = gp.quantize_w4_g256_chunk(wc, opt_clip=True)
        packed_all[r0:r1] = packed.astype("<i4", copy=False)
        scales_rm[r0:r1] = s16.astype("<f2", copy=False)

        # Dequantize for SQNR accounting
        u = packed.astype(np.uint32)
        nib = np.stack([(u >> np.uint32(4 * j)) & np.uint32(0xF) for j in range(8)], axis=-1)
        nib_i = nib.reshape(r1 - r0, k_dim).astype(np.int8)
        nib_i = np.where(nib_i >= 8, nib_i - 16, nib_i).astype(np.float32)
        sc_exp = np.repeat(s16.astype(np.float32), 256, axis=1)
        w_hat = nib_i * sc_exp
        sig_total += float(np.sum(wc.astype(np.float64) ** 2))
        err_total += float(np.sum((wc.astype(np.float64) - w_hat.astype(np.float64)) ** 2))

    sqnr = 10.0 * math.log10(sig_total / max(err_total, 1e-30)) if sig_total > 0.0 else 99.0
    scales_gm = np.ascontiguousarray(scales_rm.T, dtype="<f2")
    return packed_all.tobytes(), scales_gm.tobytes(), sqnr


class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(hlen))
            self.base = 8 + hlen

    def read_f32(self, key: str) -> np.ndarray:
        meta = self.hdr[key]
        o0, o1 = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + o0)
            raw = f.read(o1 - o0)
        dt = meta["dtype"]
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dt} for {key}")
        return arr.reshape(meta["shape"])


class GgufReader:
    TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, path: Path):
        self.path = path
        self.kv = {}
        self.tensors = {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Invalid GGUF magic in {path}"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            assert ver == 3, f"Unsupported GGUF version {ver}"
            for _ in range(nkv):
                k = self._rstr(f)
                t = struct.unpack("<I", f.read(4))[0]
                self.kv[k] = self._rval(f, t)
            align = int(self.kv.get("general.alignment", 32))
            infos = []
            for _ in range(nt):
                name = self._rstr(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                typ, rel_off = struct.unpack("<IQ", f.read(12))
                infos.append((name, dims, typ, rel_off))
            data_off = ((f.tell() + align - 1) // align) * align
            for name, dims, typ, rel_off in infos:
                self.tensors[name] = (dims, typ, data_off + rel_off)

    def _rstr(self, f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8")

    def _rval(self, f, t: int):
        if t == 8:
            return self._rstr(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            return [self._rval(f, et) for _ in range(cnt)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        return struct.unpack(fmt, f.read(self.TYPE_SIZES[t]))[0]

    def read_f32(self, name: str) -> np.ndarray:
        dims, typ, off = self.tensors[name]
        shape = tuple(reversed(dims))
        elems = 1
        for d in shape:
            elems *= d
        with open(self.path, "rb") as f:
            f.seek(off)
            if typ == 0:
                arr = np.frombuffer(f.read(elems * 4), dtype="<f4").copy()
                return arr.reshape(shape)
            elif typ == 2:
                assert len(shape) == 2 and shape[1] % 32 == 0
                rows, cols = shape
                nb = cols // 32
                raw = np.frombuffer(f.read(rows * nb * 18), dtype=np.uint8).reshape(rows * nb, 18)
                d = raw[:, :2].copy().view("<f2").astype(np.float32)
                qs = raw[:, 2:]
                lo = (qs & 0x0F).astype(np.int32) - 8
                hi = (qs >> 4).astype(np.int32) - 8
                vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
                return vals.reshape(rows, cols)
            else:
                raise ValueError(f"Unsupported GGUF tensor type {typ} for {name}")


def write_g2dm(out_path: Path, meta: dict, entries_data: list[tuple[str, int, int, int, bytes, bytes]]) -> None:
    n_entries = len(entries_data)
    dir_offset = 512
    payload_offset = align256(dir_offset + n_entries * 64)
    cur = payload_offset

    dir_records = []
    blobs = []
    for name, kind, rows, cols, d_bytes, s_bytes in entries_data:
        assert len(name.encode("ascii")) < 20, f"Name too long: {name}"
        d_off = cur
        d_sz = len(d_bytes)
        cur = align256(cur + d_sz)
        s_off = 0
        s_sz = len(s_bytes)
        if s_sz > 0:
            s_off = cur
            cur = align256(cur + s_sz)
        dir_records.append((name, kind, rows, cols, d_off, d_sz, s_off, s_sz))
        blobs.append((d_off, d_bytes))
        if s_sz > 0:
            blobs.append((s_off, s_bytes))

    file_bytes = cur
    target_layers = list(meta["target_layers"]) + [0] * (8 - len(meta["target_layers"]))

    hdr = bytearray(512)
    struct.pack_into(
        "<29I2f3I2Q",
        hdr,
        0,
        MAGIC,
        VERSION,
        meta["flags"],
        meta["n_layers"],
        meta["d_model"],
        meta["target_d_model"],
        meta["d_ff"],
        meta["n_heads"],
        meta["n_kv_heads"],
        meta["head_dim"],
        meta["swa_window"],
        meta["block_size"],
        meta["known_prefix_tokens"],
        meta["conv_kernel_size"],
        meta["conv_group_size"],
        meta["selector_rank"],
        meta["selector_top_k"],
        meta["mtp_prefix_rank"],
        meta["vocab_size"],
        meta["mask_token_id"],
        meta["n_taps"],
        *target_layers[:8],
        float(meta["rope_theta"]),
        float(meta["rms_eps"]),
        n_entries,
        dir_offset,
        0,
        payload_offset,
        file_bytes,
    )

    out_buf = bytearray(file_bytes)
    out_buf[0:512] = hdr
    for idx, (name, kind, rows, cols, d_off, d_sz, s_off, s_sz) in enumerate(dir_records):
        struct.pack_into(
            "<20s3I4Q",
            out_buf,
            dir_offset + idx * 64,
            name.encode("ascii"),
            kind,
            rows,
            cols,
            d_off,
            d_sz,
            s_off,
            s_sz,
        )
    for off, b in blobs:
        out_buf[off : off + len(b)] = b

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(out_buf)
    os.replace(tmp, out_path)


def _load_p1g_remap(remap_file: Optional[Path], remap_goss: Optional[Path]) -> np.ndarray:
    remap = tr_mod.resolve_remap(
        remap_file=remap_file,
        remap_goss=remap_goss,
        expected_sha256=tr_mod.P1G_EU_REMAP_SHA256,
    )
    assert remap.size == tr_mod.P1G_EU_VOCAB_SIZE
    assert int(remap[tr_mod.P1G_EU_MASK_TOKEN_IDX]) == tr_mod.P1G_EU_MASK_ORIG_ID
    return remap


def pack_from_hf(
    input_dir: Path,
    out_path: Path,
    remap_file: Optional[Path] = None,
    remap_goss: Optional[Path] = None,
) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((input_dir / "config.json").read_text())
    dc = cfg["dflash_config"]
    d_m = int(cfg["hidden_size"])
    d_tgt = int(dc.get("target_hidden_size", d_m))
    d_ff = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    is_narrow = (d_m != d_tgt)
    assert d_m % 256 == 0 and d_tgt % 256 == 0 and d_ff % 256 == 0
    assert head_dim == 128
    assert dc["hidden_norm_zero_centered_gamma"] is True
    assert dc["mtp_injection_mode"] == "t1_low_rank_linear_residual"

    remap = _load_p1g_remap(remap_file, remap_goss)
    reader = SafetensorsReader(input_dir / "model.safetensors")

    entries: list[tuple[str, int, int, int, bytes, bytes]] = []
    sqnrs: dict[str, float] = {}

    def add_w4(name: str, arr: np.ndarray):
        wb, sb, sq = quantize_pack_w4_g256(arr)
        sqnrs[name] = sq
        assert sq >= 18.0, f"Low SQNR {sq:.2f} dB for {name}"
        entries.append((name, KIND_W4_G256, arr.shape[0], arr.shape[1], wb, sb))
        print(f"  w4   {name:<20} {str(arr.shape):<16} SQNR={sq:5.2f} dB", flush=True)

    def add_f32(name: str, arr: np.ndarray, add_one: bool = False):
        a = arr.astype(np.float32, copy=True)
        if add_one:
            a = a + 1.0
        a = np.ascontiguousarray(a, dtype="<f4")
        entries.append((name, KIND_F32, a.shape[0] if a.ndim >= 1 else 1, int(a.size // (a.shape[0] if a.ndim >= 1 else 1)), a.tobytes(), b""))
        print(f"  f32  {name:<20} {str(a.shape):<16} mean={float(a.mean()):+.4f} (add1={add_one})", flush=True)

    def add_f16(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr.astype("<f2"))
        entries.append((name, KIND_F16, a.shape[0], a.shape[1], a.tobytes(), b""))
        print(f"  f16  {name:<20} {str(a.shape):<16}", flush=True)

    add_f32("enc_output_norm", reader.read_f32("hidden_norm.weight"), add_one=True)
    add_f32("output_norm", reader.read_f32("norm.weight"), add_one=False)
    if is_narrow:
        add_w4("embed_proj", reader.read_f32("embed_proj.weight"))
        add_w4("head_proj", reader.read_f32("head_proj.weight"))
        add_f32("head_norm", reader.read_f32("head_norm.weight"), add_one=False)

    fc_full = reader.read_f32("fc.weight")
    n_taps = len(dc["target_layer_ids"])
    assert fc_full.shape == (d_m, n_taps * d_tgt)
    for t in range(n_taps):
        add_w4(f"fc_tap.{t}", fc_full[:, t * d_tgt : (t + 1) * d_tgt].copy())

    has_sel = "candidate_selector.hidden_projection.weight" in reader.hdr
    if has_sel:
        add_w4("selector_hidden", reader.read_f32("candidate_selector.hidden_projection.weight"))
        sel_prev = reader.read_f32("candidate_selector.predecessor_codebook")[remap]
        sel_next = reader.read_f32("candidate_selector.successor_codebook")[remap]
        add_w4("selector_prev", sel_prev)
        add_w4("selector_next", sel_next)

    mtp_rank = int(dc.get("mtp_prefix_rank", 0))
    if mtp_rank > 0:
        mtp_down = reader.read_f32("mtp_prefix_conditioner.down.weight")
        mtp_up = reader.read_f32("mtp_prefix_conditioner.up.weight")
        assert mtp_down.shape == (mtp_rank, d_tgt) and mtp_up.shape == (d_m, mtp_rank)
        add_f16("mtp_down", mtp_down)
        add_f16("mtp_up_t", mtp_up.T.copy())

    for il in range(cfg["num_hidden_layers"]):
        pfx = f"layers.{il}."
        dst = f"l{il}."
        add_f32(dst + "attn_norm", reader.read_f32(pfx + "input_layernorm.weight"), add_one=False)
        add_f32(dst + "attn_conv_base", reader.read_f32(pfx + "attention_conv.base_kernel"), add_one=False)
        add_w4(dst + "attn_conv_proj", reader.read_f32(pfx + "attention_conv.kernel_projection.weight"))
        add_w4(dst + "attn_q", reader.read_f32(pfx + "self_attn.q_proj.weight"))
        add_w4(dst + "attn_k", reader.read_f32(pfx + "self_attn.k_proj.weight"))
        add_w4(dst + "attn_v", reader.read_f32(pfx + "self_attn.v_proj.weight"))
        add_f32(dst + "attn_q_norm", reader.read_f32(pfx + "self_attn.q_norm.weight"), add_one=False)
        add_f32(dst + "attn_k_norm", reader.read_f32(pfx + "self_attn.k_norm.weight"), add_one=False)
        add_w4(dst + "attn_output", reader.read_f32(pfx + "self_attn.o_proj.weight"))
        add_f32(dst + "ffn_norm", reader.read_f32(pfx + "post_attention_layernorm.weight"), add_one=False)
        add_f32(dst + "ffn_conv_base", reader.read_f32(pfx + "mlp_conv.base_kernel"), add_one=False)
        add_w4(dst + "ffn_conv_proj", reader.read_f32(pfx + "mlp_conv.kernel_projection.weight"))
        add_w4(dst + "ffn_gate", reader.read_f32(pfx + "mlp.gate_proj.weight"))
        add_w4(dst + "ffn_up", reader.read_f32(pfx + "mlp.up_proj.weight"))
        add_w4(dst + "ffn_down", reader.read_f32(pfx + "mlp.down_proj.weight"))

    spine_taps = [x + 1 for x in dc["target_layer_ids"]]
    flags = FLAG_CONV
    if has_sel:
        flags |= FLAG_SELECTOR
    if mtp_rank > 0:
        flags |= FLAG_T1_RESIDUAL
    if is_narrow:
        flags |= FLAG_NARROW_PROJ
    meta = {
        "flags": flags,
        "n_layers": cfg["num_hidden_layers"],
        "d_model": d_m,
        "target_d_model": d_tgt,
        "d_ff": d_ff,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "head_dim": head_dim,
        "swa_window": dc["swa_window_size"],
        "block_size": dc["block_size"],
        "known_prefix_tokens": dc["known_prefix_tokens"],
        "conv_kernel_size": dc["conv_kernel_size"],
        "conv_group_size": dc["conv_group_size"],
        "selector_rank": dc.get("selector_rank", 0) if has_sel else 0,
        "selector_top_k": dc.get("selector_top_k", 0) if has_sel else 0,
        "mtp_prefix_rank": mtp_rank,
        "vocab_size": len(remap),
        "mask_token_id": tr_mod.P1G_EU_MASK_TOKEN_IDX,
        "n_taps": len(spine_taps),
        "target_layers": spine_taps,
        "rope_theta": float(cfg["rope_theta"]),
        "rms_eps": float(cfg["rms_norm_eps"]),
    }
    write_g2dm(out_path, meta, entries)
    dt = time.perf_counter() - t0
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({sz_mib:.2f} MiB, min_SQNR={min(sqnrs.values()):.2f} dB) in {dt:.2f} s", flush=True)


def pack_synthetic_compact(
    out_path: Path,
    *,
    n_layers: int = 2,
    d_model: int = 2048,
    d_ff: int = 6144,
    n_heads: int = 16,
    n_kv_heads: int = 4,
    conv_k: int = 4,
    conv_g: int = 128,
    t1_residual: bool = True,
    seed: int = 20261202,
) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d_tgt = 5120
    head_dim = 128
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    assert d_model % conv_g == 0, f"d_model={d_model} must be divisible by conv_g={conv_g}"
    dyn_dim = 2 * conv_k * (d_model // conv_g)
    mtp_rank = 256 if t1_residual else 0

    entries: list[tuple[str, int, int, int, bytes, bytes]] = []
    sqnrs: dict[str, float] = {}

    def rand_w(rows: int, cols: int) -> np.ndarray:
        scale = 1.0 / math.sqrt(float(cols))
        return rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)

    def add_w4(name: str, arr: np.ndarray):
        wb, sb, sq = quantize_pack_w4_g256(arr)
        sqnrs[name] = sq
        entries.append((name, KIND_W4_G256, arr.shape[0], arr.shape[1], wb, sb))

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype="<f4")
        rows = a.shape[0] if a.ndim >= 1 else 1
        cols = int(a.size // rows)
        entries.append((name, KIND_F32, rows, cols, a.tobytes(), b""))

    def add_f16(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr.astype("<f2"))
        entries.append((name, KIND_F16, a.shape[0], a.shape[1], a.tobytes(), b""))

    add_f32("enc_output_norm", np.ones((d_model,), dtype=np.float32))
    add_f32("output_norm", np.ones((d_model,), dtype=np.float32))
    add_w4("embed_proj", rand_w(d_model, d_tgt))
    add_w4("head_proj", rand_w(d_tgt, d_model))
    add_f32("head_norm", np.ones((d_tgt,), dtype=np.float32))

    for t in range(5):
        add_w4(f"fc_tap.{t}", rand_w(d_model, d_tgt))

    if t1_residual:
        add_f16("mtp_down", rand_w(mtp_rank, d_tgt))
        add_f16("mtp_up_t", rand_w(mtp_rank, d_model))

    for il in range(n_layers):
        dst = f"l{il}."
        add_f32(dst + "attn_norm", np.ones((d_model,), dtype=np.float32))
        add_f32(dst + "attn_conv_base", np.zeros((2, conv_k, d_model), dtype=np.float32))
        add_w4(dst + "attn_conv_proj", rand_w(dyn_dim, d_model))
        add_w4(dst + "attn_q", rand_w(q_dim, d_model))
        add_w4(dst + "attn_k", rand_w(kv_dim, d_model))
        add_w4(dst + "attn_v", rand_w(kv_dim, d_model))
        add_f32(dst + "attn_q_norm", np.ones((head_dim,), dtype=np.float32))
        add_f32(dst + "attn_k_norm", np.ones((head_dim,), dtype=np.float32))
        add_w4(dst + "attn_output", rand_w(d_model, q_dim))
        add_f32(dst + "ffn_norm", np.ones((d_model,), dtype=np.float32))
        add_f32(dst + "ffn_conv_base", np.zeros((2, conv_k, d_model), dtype=np.float32))
        add_w4(dst + "ffn_conv_proj", rand_w(dyn_dim, d_model))
        add_w4(dst + "ffn_gate", rand_w(d_ff, d_model))
        add_w4(dst + "ffn_up", rand_w(d_ff, d_model))
        add_w4(dst + "ffn_down", rand_w(d_model, d_ff))

    flags = FLAG_CONV | FLAG_NARROW_PROJ
    if t1_residual:
        flags |= FLAG_T1_RESIDUAL
    meta = {
        "flags": flags,
        "n_layers": n_layers,
        "d_model": d_model,
        "target_d_model": d_tgt,
        "d_ff": d_ff,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "swa_window": 2048,
        "block_size": 8,
        "known_prefix_tokens": 2 if t1_residual else 1,
        "conv_kernel_size": conv_k,
        "conv_group_size": conv_g,
        "selector_rank": 0,
        "selector_top_k": 0,
        "mtp_prefix_rank": mtp_rank,
        "vocab_size": tr_mod.P1G_EU_VOCAB_SIZE,
        "mask_token_id": tr_mod.P1G_EU_MASK_TOKEN_IDX,
        "n_taps": 5,
        "target_layers": [6, 20, 34, 48, 62],
        "rope_theta": 1e7,
        "rms_eps": 1e-6,
    }
    write_g2dm(out_path, meta, entries)
    dt = time.perf_counter() - t0
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote synthetic compact {out_path} ({sz_mib:.2f} MiB, t1_res={t1_residual}, min_SQNR={min(sqnrs.values()):.2f} dB) in {dt:.2f} s", flush=True)


def pack_from_gguf(input_gguf: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    reader = GgufReader(input_gguf)
    kv = reader.kv
    assert kv["dflash.block_count"] == 5
    assert kv["dflash.embedding_length"] == 5120
    assert kv["dflash.target_layers"] == [6, 20, 34, 48, 62]
    assert kv["tokenizer.ggml.mask_token_id"] == tr_mod.P1G_EU_MASK_TOKEN_IDX

    entries: list[tuple[str, int, int, int, bytes, bytes]] = []
    sqnrs: dict[str, float] = {}

    def add_w4(name: str, arr: np.ndarray):
        wb, sb, sq = quantize_pack_w4_g256(arr)
        sqnrs[name] = sq
        assert sq >= 18.0, f"Low SQNR {sq:.2f} dB for {name}"
        entries.append((name, KIND_W4_G256, arr.shape[0], arr.shape[1], wb, sb))
        print(f"  w4   {name:<20} {str(arr.shape):<16} SQNR={sq:5.2f} dB", flush=True)

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype="<f4")
        rows = a.shape[0] if a.ndim >= 1 else 1
        cols = int(a.size // rows)
        entries.append((name, KIND_F32, rows, cols, a.tobytes(), b""))
        print(f"  f32  {name:<20} {str(a.shape):<16} mean={float(a.mean()):+.4f}", flush=True)

    add_f32("enc_output_norm", reader.read_f32("enc.output_norm.weight"))
    add_f32("output_norm", reader.read_f32("output_norm.weight"))

    fc_full = reader.read_f32("fc.weight")
    assert fc_full.shape == (5120, 25600)
    for t in range(5):
        add_w4(f"fc_tap.{t}", fc_full[:, t * 5120 : (t + 1) * 5120].copy())

    add_w4("selector_hidden", reader.read_f32("selector_hidden.weight"))
    add_w4("selector_prev", reader.read_f32("selector_predecessor.weight"))
    add_w4("selector_next", reader.read_f32("selector_successor.weight"))

    for il in range(5):
        pfx = f"blk.{il}."
        dst = f"l{il}."
        add_f32(dst + "attn_norm", reader.read_f32(pfx + "attn_norm.weight"))
        add_f32(dst + "attn_conv_base", reader.read_f32(pfx + "attn_conv_base"))
        add_w4(dst + "attn_conv_proj", reader.read_f32(pfx + "attn_conv_proj.weight"))
        add_w4(dst + "attn_q", reader.read_f32(pfx + "attn_q.weight"))
        add_w4(dst + "attn_k", reader.read_f32(pfx + "attn_k.weight"))
        add_w4(dst + "attn_v", reader.read_f32(pfx + "attn_v.weight"))
        add_f32(dst + "attn_q_norm", reader.read_f32(pfx + "attn_q_norm.weight"))
        add_f32(dst + "attn_k_norm", reader.read_f32(pfx + "attn_k_norm.weight"))
        add_w4(dst + "attn_output", reader.read_f32(pfx + "attn_output.weight"))
        add_f32(dst + "ffn_norm", reader.read_f32(pfx + "ffn_norm.weight"))
        add_f32(dst + "ffn_conv_base", reader.read_f32(pfx + "ffn_conv_base"))
        add_w4(dst + "ffn_conv_proj", reader.read_f32(pfx + "ffn_conv_proj.weight"))
        add_w4(dst + "ffn_gate", reader.read_f32(pfx + "ffn_gate.weight"))
        add_w4(dst + "ffn_up", reader.read_f32(pfx + "ffn_up.weight"))
        add_w4(dst + "ffn_down", reader.read_f32(pfx + "ffn_down.weight"))

    meta = {
        "flags": FLAG_CONV | FLAG_SELECTOR,
        "n_layers": int(kv["dflash.block_count"]),
        "d_model": int(kv["dflash.embedding_length"]),
        "target_d_model": int(kv["dflash.embedding_length"]),
        "d_ff": int(kv["dflash.feed_forward_length"]),
        "n_heads": int(kv["dflash.attention.head_count"]),
        "n_kv_heads": int(kv["dflash.attention.head_count_kv"]),
        "head_dim": int(kv["dflash.attention.key_length"]),
        "swa_window": int(kv["dflash.attention.sliding_window"]),
        "block_size": int(kv["dflash.block_size"]),
        "known_prefix_tokens": 1,
        "conv_kernel_size": int(kv["dflash.conv_kernel_size"]),
        "conv_group_size": int(kv["dflash.conv_group_size"]),
        "selector_rank": int(kv["dflash.selector_rank"]),
        "selector_top_k": int(kv["dflash.selector_top_k"]),
        "mtp_prefix_rank": 0,
        "vocab_size": tr_mod.P1G_EU_VOCAB_SIZE,
        "mask_token_id": int(kv["tokenizer.ggml.mask_token_id"]),
        "n_taps": 5,
        "target_layers": [int(x) for x in kv["dflash.target_layers"]],
        "rope_theta": float(kv["dflash.rope.freq_base"]),
        "rms_eps": float(kv["dflash.attention.layer_norm_rms_epsilon"]),
    }
    write_g2dm(out_path, meta, entries)
    dt = time.perf_counter() - t0
    sz_mib = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({sz_mib:.2f} MiB, min_SQNR={min(sqnrs.values()):.2f} dB) in {dt:.2f} s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack DFlash2 / DMTP drafters into G2DM v1 binary (CPU-only).")
    ap.add_argument("--source", choices=("hf", "gguf", "synthetic-compact"), required=True)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--remap-file", type=Path, default=None, help="Standalone uint32 token_remap file (preferred)")
    ap.add_argument("--remap-goss", "--goss-remap", dest="remap_goss", type=Path, default=None,
                    help="Fallback .goss file to extract token_remap from")
    ap.add_argument("--no-t1-residual", action="store_true")
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=2048)
    ap.add_argument("--d-ff", type=int, default=6144)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--conv-k", type=int, default=4)
    ap.add_argument("--conv-g", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args(argv)
    if args.source == "hf":
        assert args.input is not None, "--input is required for --source hf"
        pack_from_hf(args.input, args.output, remap_file=args.remap_file, remap_goss=args.remap_goss)
    elif args.source == "gguf":
        assert args.input is not None, "--input is required for --source gguf"
        pack_from_gguf(args.input, args.output)
    else:
        pack_synthetic_compact(
            args.output,
            n_layers=args.n_layers,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            conv_k=args.conv_k,
            conv_g=args.conv_g,
            t1_residual=not args.no_t1_residual,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

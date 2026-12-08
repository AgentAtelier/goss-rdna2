#!/usr/bin/env python3
"""Full 64-layer sequential nl4_i8_g256 GPTQ calibration & .goss v1/v2 container packing.

Requires ROCm PyTorch for full GPU calibration; `--self-test` and `--prep-copy-only`
run purely on CPU with zero GPU or PyTorch dependency.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

import goss_pack as gp  # noqa: E402

CLEAN_DOMAINS = ("code_2k", "prose_2k", "math_real_2k")
FIRST = 1024
OPTCLIP_ALPHAS = gp.OPTCLIP_ALPHAS
LLOYD_INT8_SORTED = gp.LLOYD_INT8_SORTED
LLOYD_MAG = gp.LLOYD_MAG
IDX_TO_NIBBLE = gp.IDX_TO_NIBBLE

V05_Q8Q8_PY_REF = {
    "code_2k": 0.028356,
    "prose_2k": 0.178450,
    "math_real_2k": 0.026700,
    "mean3": 0.077835,
}


def decode4_nl4_i8_cpu_ref(word_u32: int) -> Tuple[int, int, int, int]:
    """Exact bit-for-bit Python mirror of HIP decode4_nl4_i8(uint32_t x)."""
    out = []
    for b in range(4):
        nib = (word_u32 >> (8 * b)) & 0xF
        mag = LLOYD_MAG[nib & 7]
        val = -mag if (nib & 8) else mag
        out.append(val)
    return (out[0], out[1], out[2], out[3])


def self_test_packing() -> None:
    """CPU-only pure-NumPy verification that pack_nl4_indices_to_u32 <-> decode4_nl4_i8 is exact."""
    rng = np.random.default_rng(12345)
    idx_np = rng.integers(0, 16, size=(17, 256), dtype=np.int64)
    packed = gp.pack_nl4_indices_to_u32_np(idx_np)
    assert packed.shape == (17, 32) and packed.dtype == np.dtype("<u4")
    for r in range(17):
        for g8 in range(32):
            w = int(packed[r, g8])
            lo4 = decode4_nl4_i8_cpu_ref(w)
            hi4 = decode4_nl4_i8_cpu_ref(w >> 4)
            got = lo4 + hi4
            exp = tuple(LLOYD_INT8_SORTED[int(idx_np[r, g8 * 8 + j])] for j in range(8))
            assert got == exp, f"Mismatch at r={r} g8={g8}: got={got} exp={exp}"
    print("[self-test] pack_nl4_indices_to_u32 <-> decode4_nl4_i8: PASS (4,352/4,352 exact)", flush=True)


def _hash_range(fd: int, offset: int, byte_count: int) -> str:
    return gp.hash_fd_range(fd, offset, byte_count).hex()


def prep_base_copy(base_goss: Path, wip_path: Path, copy_chunk_mb: int = 64) -> dict:
    """CPU-only streaming byte-for-byte copy of base .goss to wip_path."""
    t0 = time.monotonic()
    hdr, _specs, _remap = gp.parse_goss_container(base_goss)
    wip_path.parent.mkdir(parents=True, exist_ok=True)
    if wip_path.exists() and wip_path.stat().st_size == hdr["file_bytes"]:
        print(f"[prep] reusing existing wip container {wip_path} ({hdr['file_bytes']} B)", flush=True)
        return hdr
    chunk_bytes = copy_chunk_mb * 1024 * 1024
    copied = 0
    with open(base_goss, "rb") as src, open(wip_path, "wb") as dst:
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            dst.write(buf)
            copied += len(buf)
        dst.flush()
    assert copied == hdr["file_bytes"], f"Copied {copied} != expected {hdr['file_bytes']}"
    print(
        f"[prep] copied {base_goss.name} -> {wip_path} ({copied / (1024**3):.2f} GiB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return hdr


def verify_and_finalize_goss(
    base_goss: Path,
    wip_path: Path,
    out_goss: Path,
    format_version: int = gp.GOSS_VERSION_V2,
    rope_dim: int = 64,
    rope_theta: float = 10000000.0,
    rms_norm_eps: float = 1e-6,
    compute_payload_sha: bool = True,
) -> dict:
    """Verify non-trunk tensors byte-for-byte, finalize v1/v2 NL4 header metadata, and atomically rename."""
    t0 = time.monotonic()
    hdr, specs, remap = gp.parse_goss_container(base_goss)
    out_hdr, out_specs, out_remap = gp.parse_goss_container(wip_path)
    assert out_hdr["file_bytes"] == hdr["file_bytes"], "Output file_bytes changed"
    assert len(out_specs) == len(specs), "Descriptor count changed"
    assert np.array_equal(out_remap, remap), "token_remap changed"

    non_trunk_specs = [d for d in specs if not gp.is_trunk_w4_g256(d)]
    fd_base = os.open(str(base_goss), os.O_RDONLY)
    fd_out = os.open(str(wip_path), os.O_RDWR)
    try:
        for d in non_trunk_specs:
            if _hash_range(fd_base, d.data_offset, d.data_bytes) != _hash_range(
                fd_out, d.data_offset, d.data_bytes
            ):
                raise AssertionError(f"Non-trunk tensor data corrupted: {d.name}")
            if d.scale_bytes > 0:
                if _hash_range(fd_base, d.scale_offset, d.scale_bytes) != _hash_range(
                    fd_out, d.scale_offset, d.scale_bytes
                ):
                    raise AssertionError(f"Non-trunk tensor scales corrupted: {d.name}")

        new_digest = gp.rewrite_container_metadata(
            fd_out,
            out_hdr,
            out_specs,
            out_remap,
            format_version=format_version,
            trunk_encoding=gp.TRUNK_ENC_NL4,
            rope_dim=rope_dim,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            compute_payload_sha=compute_payload_sha,
        )
        os.fsync(fd_out)
    finally:
        os.close(fd_base)
        os.close(fd_out)

    os.replace(wip_path, out_goss)
    return {
        "file_bytes": hdr["file_bytes"],
        "format_version": format_version,
        "trunk_encoding": "nl4" if format_version == gp.GOSS_VERSION_V2 else "unspecified",
        "header_dir_sha256": new_digest,
        "non_trunk_byte_verified": len(non_trunk_specs),
        "verify_s": round(time.monotonic() - t0, 2),
    }


def _require_rocm_torch():
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ROCm PyTorch (`torch` with HIP/CUDA device support) is required for GPU NL4 GPTQ calibration. "
            "Install ROCm PyTorch in a venv before running `nl4-calibrate`, or pass `--self-test` / `--prep-copy-only` for CPU-only mode."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "ROCm GPU not visible (`torch.cuda.is_available() == False`). "
            "Run on an idle GPU with ROCR_VISIBLE_DEVICES set appropriately."
        )
    return torch, F


def run_calibration(args: argparse.Namespace) -> int:
    torch, F = _require_rocm_torch()
    from arch_qwen35 import Qwen35Hybrid

    bf16_dir: Path = args.bf16_dir
    base_goss: Path = args.base_goss
    calib_bin: Path = args.calib_bin
    out_dir: Path = args.out_dir
    if bf16_dir is None or base_goss is None or calib_bin is None or out_dir is None:
        raise ValueError("--bf16-dir, --base-goss, --calib-bin, and --out-dir are required for calibration")

    if args.calib_helpers_dir is not None and str(args.calib_helpers_dir) not in sys.path:
        sys.path.insert(0, str(args.calib_helpers_dir))

    cfg = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
    rope_dim, rope_theta, rms_norm_eps = Qwen35Hybrid.extract_rope_and_norm(cfg)

    @torch.no_grad()
    def pack_nl4_indices_to_u32(idx_2d: "torch.Tensor") -> np.ndarray:
        return gp.pack_nl4_indices_to_u32_np(idx_2d.to(torch.int64).cpu().numpy())

    @torch.no_grad()
    def optclip_nl4_group(grp, levels, mids, alphas=OPTCLIP_ALPHAS):
        amax = grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        best_err = torch.full((grp.shape[0], 1), float("inf"), dtype=torch.float32, device=grp.device)
        best_s16 = torch.zeros((grp.shape[0], 1), dtype=torch.float16, device=grp.device)
        for a in alphas:
            s16 = (amax * a).to(torch.float16)
            s32 = s16.to(torch.float32)
            inv = torch.where(s32 > 0.0, 1.0 / s32.clamp(min=1e-38), torch.zeros_like(s32))
            idx = torch.bucketize(grp * inv, mids)
            hat = levels[idx] * s32
            err = (grp - hat).square().sum(dim=-1, keepdim=True)
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_s16 = torch.where(m, s16, best_s16)
        return best_s16.squeeze(-1)

    @torch.no_grad()
    def gptq_quantize_nl4_pack(w_rot, hinv_u, dead, group_size: int = 256, blocksize: int = 128):
        dev = w_rot.device
        m_dim, k_dim = w_rot.shape
        eff_bs = min(blocksize, group_size)
        assert k_dim % group_size == 0 and group_size % eff_bs == 0
        n_grp = k_dim // group_size

        w_work = w_rot.to(torch.float32).clone()
        if dead.any():
            w_work[:, dead] = 0.0
        w_hat_all = torch.zeros_like(w_work)
        idx_all = torch.empty((m_dim, k_dim), dtype=torch.uint8, device=dev)
        scales_gm = torch.empty((n_grp, m_dim), dtype=torch.float16, device=dev)

        levels = torch.tensor(LLOYD_INT8_SORTED, dtype=torch.float32, device=dev) / 127.0
        mids = (0.5 * (levels[:-1] + levels[1:])).contiguous()

        cur_s32 = None
        inv_s = None
        for i1 in range(0, k_dim, eff_bs):
            i2 = min(i1 + eff_bs, k_dim)
            cnt = i2 - i1
            w1 = w_work[:, i1:i2].clone()
            err1 = torch.zeros((m_dim, cnt), dtype=torch.float32, device=dev)
            hinv1 = hinv_u[i1:i2, i1:i2]

            for i in range(cnt):
                col = i1 + i
                if col % group_size == 0:
                    if i2 < col + group_size:
                        grp = torch.cat([w1[:, i:], w_work[:, i2 : col + group_size]], dim=1)
                    else:
                        grp = w1[:, i : i + group_size]
                    s16 = optclip_nl4_group(grp, levels, mids, OPTCLIP_ALPHAS)
                    scales_gm[col // group_size] = s16
                    cur_s32 = s16.to(torch.float32)
                    inv_s = torch.where(cur_s32 > 0.0, 1.0 / cur_s32.clamp(min=1e-38), torch.zeros_like(cur_s32))

                w_col = w1[:, i]
                idx = torch.bucketize(w_col * inv_s, mids)
                w_hat = levels[idx] * cur_s32
                w_hat_all[:, col] = w_hat
                idx_all[:, col] = idx.to(torch.uint8)

                err = (w_col - w_hat) / hinv1[i, i]
                err1[:, i] = err
                if i + 1 < cnt:
                    w1[:, i + 1 :].sub_(torch.outer(err, hinv1[i, i + 1 :]))
            if i2 < k_dim:
                w_work[:, i2:].addmm_(err1, hinv_u[i1:i2, i2:], beta=1.0, alpha=-1.0)

        packed_u32 = pack_nl4_indices_to_u32(idx_all)
        scales_np = scales_gm.cpu().numpy().astype("<f2", copy=False)
        del idx_all, scales_gm, w_work
        return w_hat_all, packed_u32, scales_np

    @torch.no_grad()
    def act_quant_i8(x_rot):
        amax = x_rot.abs().amax(dim=-1, keepdim=True)
        scale = amax / 127.0
        inv = torch.where(amax > 0.0, 127.0 / amax.clamp(min=1e-38), torch.zeros_like(amax))
        return torch.clamp(torch.round(x_rot * inv), -127.0, 127.0) * scale

    @torch.no_grad()
    def quant_w8_row_dequant(w_rot):
        amax = w_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = amax / 127.0
        q = torch.clamp(torch.round(w_rot / scale), -127.0, 127.0)
        return q * scale

    import run_step2_probe as P  # type: ignore  # noqa: E402

    dev = torch.device("cuda")
    print(f"[nl4-calibrate] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_goss = out_dir / "daisyrose-27b-nl4-i8-g256.goss"
    wip_goss = out_dir / "daisyrose-27b-nl4-i8-g256.goss.wip"
    ckpt_path = out_dir / "nl4_resume_state.pt"
    out_json = out_dir / "stage3b_calibrate_pack_results.json"

    prep_base_copy(base_goss, wip_goss)
    _hdr, specs, _remap = gp.parse_goss_container(base_goss)
    desc_by_name = {d.name: d for d in specs}
    trunk_expected = {d.name for d in specs if gp.is_trunk_w4_g256(d)}

    geom = P.geom_of()
    reader = P.G.GossReader(base_goss)
    loader = P.CAL.NVMeLayerLoader(bf16_dir, geom)

    @torch.no_grad()
    def lin_rot(x_rot, w_rot_hat):
        return F.linear(act_quant_i8(x_rot), w_rot_hat)

    @torch.no_grad()
    def lin_unrot(x, w_rot_hat, fp16_spill: bool = False):
        xr = P.sim.h1024_transform(x, 0, True)
        if fp16_spill:
            xr = xr.to(torch.float16).to(torch.float32)
        return lin_rot(xr, w_rot_hat)

    @torch.no_grad()
    def gqa_mixer_q8q8(qg, k_proj, v_proj, q_norm_w, k_norm_w):
        bsz, seq_len, _ = qg.shape
        nh, nkv, hd = geom.n_heads, geom.n_kv_heads, geom.head_dim
        kv_group = nh // nkv
        qg_r = qg.to(torch.float32).reshape(bsz, seq_len, nh, 2, hd)
        q = qg_r[:, :, :, 0, :]
        gate = qg_r[:, :, :, 1, :].reshape(bsz, seq_len, nh * hd)
        k = k_proj.to(torch.float32).reshape(bsz, seq_len, nkv, hd)
        v = v_proj.to(torch.float32).reshape(bsz, seq_len, nkv, hd)
        q = P.sim.goss_rmsnorm(q, q_norm_w, eps=geom.rms_norm_eps, plus_one=False)
        k = P.sim.goss_rmsnorm(k, k_norm_w, eps=geom.rms_norm_eps, plus_one=False)
        q = P.CAL.apply_partial_neox_rope_batched(q, n_rot=geom.n_rot, rope_theta=geom.rope_theta)
        k = P.CAL.apply_partial_neox_rope_batched(k, n_rot=geom.n_rot, rope_theta=geom.rope_theta)
        k = P.sim.quant_dequant_q8_per32(k)
        v = P.sim.quant_dequant_q8_per32(v)
        q_sdpa = q.transpose(1, 2)
        k_sdpa = k.repeat_interleave(kv_group, dim=2).transpose(1, 2)
        v_sdpa = v.repeat_interleave(kv_group, dim=2).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=1.0 / math.sqrt(hd))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, nh * hd)
        return attn_out * torch.sigmoid(gate)

    @torch.no_grad()
    def forward_eval_layer(x, w_q, nonlin, il):
        eps = geom.rms_norm_eps
        is_gdn = geom.layer_types[il] == "linear_attention"
        hn = P.sim.goss_rmsnorm(x, nonlin["attn_norm"], eps=eps, plus_one=False)
        hn_r = P.sim.h1024_transform(hn, 0, True)
        if is_gdn:
            qkvz = lin_rot(hn_r, w_q["attn_qkv_gate"])
            ba = lin_rot(hn_r, w_q["ssm_beta_alpha"])
            gated = P.CAL.gdn_chunked_wy_batched(
                qkvz, ba, nonlin["ssm_conv1d"], nonlin["ssm_dt_bias"],
                nonlin["ssm_a"], nonlin["ssm_norm"], geom, chunk_size=64,
            )
            del qkvz, ba
            mix = lin_unrot(gated, w_q["ssm_out"])
        else:
            q = lin_rot(hn_r, w_q["attn_q"])
            k = lin_rot(hn_r, w_q["attn_k"])
            v = lin_rot(hn_r, w_q["attn_v"])
            gated = gqa_mixer_q8q8(q, k, v, nonlin["attn_q_norm"], nonlin["attn_k_norm"])
            del q, k, v
            mix = lin_unrot(gated, w_q["attn_output"])
        del hn, hn_r, gated
        res = x + mix
        pn = P.sim.goss_rmsnorm(res, nonlin["post_attention_norm"], eps=eps, plus_one=False)
        pn_r = P.sim.h1024_transform(pn, 0, True)
        sw = F.silu(lin_rot(pn_r, w_q["ffn_gate"])) * lin_rot(pn_r, w_q["ffn_up"])
        out = lin_unrot(sw, w_q["ffn_down"], fp16_spill=True)
        return res + out

    start_layer = 0
    layer_logs: List[Dict[str, Any]] = []
    replaced_names: set[str] = set()
    eval_enabled = not args.skip_eval

    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_layer = int(ck["next_layer"])
        calib_h = ck["calib_h"]
        eval_h = ck.get("eval_h", {})
        eval_h_w8 = ck.get("eval_h_w8", {})
        layer_logs = ck["layer_logs"]
        replaced_names = set(ck["replaced_names"])
        print(f"[nl4-calibrate] Resumed at layer {start_layer}/64 (replaced={len(replaced_names)})", flush=True)
    else:
        emb = reader.dequant("token_embd.weight", device=torch.device("cpu"))
        cal_ids = np.frombuffer(calib_bin.read_bytes(), dtype="<i4").reshape(32, 2048)
        calib_h = emb[torch.from_numpy(cal_ids.copy()).long()].to(torch.float16).contiguous()
        eval_h = {}
        eval_h_w8 = {}
        if eval_enabled:
            for dom in CLEAN_DOMAINS:
                d_ids = P.S1.read_ids(dom)
                h0 = emb[torch.as_tensor(d_ids, dtype=torch.long)].unsqueeze(0).to(torch.float16).contiguous()
                eval_h[dom] = h0
                eval_h_w8[dom] = h0.clone()
        del emb
        gc.collect()

    fd_wip = os.open(str(wip_goss), os.O_RDWR)
    t0_all = time.monotonic()
    try:
        for il in range(start_layer, geom.n_layers):
            t_ld = time.monotonic()
            lw = loader.load_layer_goss_canonical(il)
            nonlin = P.split_nonlin(lw, dev)
            keys = P.trunk_keys(geom, il)
            w_bf = {k: lw[k].to(dev, dtype=torch.float32) for k in keys}
            lw.clear()
            ld_s = time.monotonic() - t_ld

            t_cal = time.monotonic()
            n_seqs, seq_len, d = calib_h.shape
            n_train = n_seqs - 2
            n_tok = n_train * seq_len
            eps = geom.rms_norm_eps
            is_gdn = geom.layer_types[il] == "linear_attention"
            mix_keys = ["attn_qkv_gate", "ssm_beta_alpha"] if is_gdn else ["attn_q", "attn_k", "attn_v"]
            mix_out = "ssm_out" if is_gdn else "attn_output"

            def run_gptq(w_mat, hi, dead):
                wr = P.sim.h1024_transform(w_mat, 0, True).contiguous()
                return gptq_quantize_nl4_pack(wr, hi, dead, group_size=256, blocksize=128)

            w_q: Dict[str, Any] = {}
            packed_layer: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

            h_in = torch.zeros((d, d), dtype=torch.float32, device=dev)
            for s0 in range(0, n_train, 2):
                s1 = min(s0 + 2, n_train)
                xb = calib_h[s0:s1].to(dev, dtype=torch.float32)
                hn = P.sim.goss_rmsnorm(xb, nonlin["attn_norm"], eps=eps, plus_one=False)
                hn_r = P.sim.h1024_transform(hn, 0, True).reshape(-1, d)
                h_in.addmm_(hn_r.T, hn_r, beta=1.0, alpha=2.0 / float(n_tok))
                del xb, hn, hn_r
            hi_in, d_in, _ = P.CAL.compute_hinv_upper_cholesky(h_in, base_damp=0.01)
            del h_in

            for k in mix_keys:
                wh, pk, sc = run_gptq(w_bf[k], hi_in, d_in)
                w_q[k] = wh
                packed_layer[k] = (pk, sc)
            del hi_in, d_in

            mix_kdim = w_bf[mix_out].shape[1]
            h_mix = torch.zeros((mix_kdim, mix_kdim), dtype=torch.float32, device=dev)
            gated_buf = torch.empty((n_seqs, seq_len, mix_kdim), dtype=torch.float16, device="cpu")
            for s0 in range(0, n_seqs, 2):
                s1 = min(s0 + 2, n_seqs)
                xb = calib_h[s0:s1].to(dev, dtype=torch.float32)
                hn = P.sim.goss_rmsnorm(xb, nonlin["attn_norm"], eps=eps, plus_one=False)
                hn_r = P.sim.h1024_transform(hn, 0, True)
                if is_gdn:
                    qkvz = lin_rot(hn_r, w_q["attn_qkv_gate"])
                    ba = lin_rot(hn_r, w_q["ssm_beta_alpha"])
                    gated = P.CAL.gdn_chunked_wy_batched(
                        qkvz, ba, nonlin["ssm_conv1d"], nonlin["ssm_dt_bias"],
                        nonlin["ssm_a"], nonlin["ssm_norm"], geom, chunk_size=64,
                    )
                    del qkvz, ba
                else:
                    q = lin_rot(hn_r, w_q["attn_q"])
                    k = lin_rot(hn_r, w_q["attn_k"])
                    v = lin_rot(hn_r, w_q["attn_v"])
                    gated = gqa_mixer_q8q8(q, k, v, nonlin["attn_q_norm"], nonlin["attn_k_norm"])
                    del q, k, v
                gated_buf[s0:s1] = gated.to(torch.float16).cpu()
                if s0 < n_train:
                    t_end = min(s1, n_train) - s0
                    gr = P.sim.h1024_transform(gated[:t_end], 0, True).reshape(-1, mix_kdim)
                    h_mix.addmm_(gr.T, gr, beta=1.0, alpha=2.0 / float(n_tok))
                    del gr
                del xb, hn, hn_r, gated

            hi_mix, d_mix, _ = P.CAL.compute_hinv_upper_cholesky(h_mix, base_damp=0.01)
            del h_mix
            wh, pk, sc = run_gptq(w_bf[mix_out], hi_mix, d_mix)
            w_q[mix_out] = wh
            packed_layer[mix_out] = (pk, sc)
            del hi_mix, d_mix

            h_ffn = torch.zeros((d, d), dtype=torch.float32, device=dev)
            res_buf = torch.empty_like(calib_h)
            pn_buf = torch.empty_like(calib_h)
            act_amax = torch.zeros((geom.d_ff,), dtype=torch.float32, device=dev)
            for s0 in range(0, n_seqs, 2):
                s1 = min(s0 + 2, n_seqs)
                xb = calib_h[s0:s1].to(dev, dtype=torch.float32)
                gb = gated_buf[s0:s1].to(dev, dtype=torch.float32)
                mix = lin_unrot(gb, w_q[mix_out])
                rb = xb + mix
                res_buf[s0:s1] = rb.to(torch.float16).cpu()
                pn = P.sim.goss_rmsnorm(rb, nonlin["post_attention_norm"], eps=eps, plus_one=False)
                pn_buf[s0:s1] = pn.to(torch.float16).cpu()
                if s0 < n_train:
                    t_end = min(s1, n_train) - s0
                    pn_t = pn[:t_end]
                    pn_r = P.sim.h1024_transform(pn_t, 0, True).reshape(-1, d)
                    h_ffn.addmm_(pn_r.T, pn_r, beta=1.0, alpha=2.0 / float(n_tok))
                    sw_ref = F.silu(F.linear(pn_t, w_bf["ffn_gate"])) * F.linear(pn_t, w_bf["ffn_up"])
                    act_amax = torch.maximum(act_amax, sw_ref.abs().amax(dim=(0, 1)))
                    del pn_t, pn_r, sw_ref
                del xb, gb, mix, rb, pn
            del gated_buf

            hi_ffn, d_ffn, _ = P.CAL.compute_hinv_upper_cholesky(h_ffn, base_damp=0.01)
            del h_ffn
            wh, pk, sc = run_gptq(w_bf["ffn_gate"], hi_ffn, d_ffn)
            w_q["ffn_gate"] = wh
            packed_layer["ffn_gate"] = (pk, sc)

            pn_eval = pn_buf[n_train:].to(dev, dtype=torch.float32).reshape(-1, d)
            pn_eval_r = P.sim.h1024_transform(pn_eval, 0, True)
            y_ref = F.linear(
                F.silu(F.linear(pn_eval, w_bf["ffn_gate"])) * F.linear(pn_eval, w_bf["ffn_up"]),
                w_bf["ffn_down"],
            )
            g_eval_q = F.silu(lin_rot(pn_eval_r, w_q["ffn_gate"]))
            sq_s, _ = P.CAL.compute_ffn_smoothquant_scales(act_amax, w_bf["ffn_up"], w_bf["ffn_down"], sq_alpha=0.5)

            cands = {}
            for tag, use_sq in (("nosq", False), ("sq05", True)):
                w_u = (w_bf["ffn_up"] / sq_s.unsqueeze(-1)).contiguous() if use_sq else w_bf["ffn_up"]
                w_d = (w_bf["ffn_down"] * sq_s.unsqueeze(0)).contiguous() if use_sq else w_bf["ffn_down"]
                w_u_hat, pk_u, sc_u = run_gptq(w_u, hi_ffn, d_ffn)

                h_dn = torch.zeros((geom.d_ff, geom.d_ff), dtype=torch.float32, device=dev)
                for s0 in range(0, n_train, 2):
                    s1 = min(s0 + 2, n_train)
                    pn = pn_buf[s0:s1].to(dev, dtype=torch.float32)
                    pn_r = P.sim.h1024_transform(pn, 0, True)
                    sw = F.silu(lin_rot(pn_r, w_q["ffn_gate"])) * lin_rot(pn_r, w_u_hat)
                    sw_r = P.sim.h1024_transform(sw, 0, True).reshape(-1, geom.d_ff)
                    h_dn.addmm_(sw_r.T, sw_r, beta=1.0, alpha=2.0 / float(n_tok))
                    del pn, pn_r, sw, sw_r
                hi_dn, d_dn, _ = P.CAL.compute_hinv_upper_cholesky(h_dn, base_damp=0.01)
                del h_dn
                w_d_hat, pk_d, sc_d = run_gptq(w_d, hi_dn, d_dn)
                del hi_dn, d_dn

                sw_ev = g_eval_q * lin_rot(pn_eval_r, w_u_hat)
                y_hat = lin_unrot(sw_ev, w_d_hat, fp16_spill=True)
                mse = float((y_hat - y_ref).square().mean().item())
                cands[tag] = (mse, w_u_hat.to(torch.float16).cpu(), w_d_hat.to(torch.float16).cpu(), pk_u, sc_u, pk_d, sc_d)
                del w_u_hat, w_d_hat, sw_ev, y_hat
                if use_sq:
                    del w_u, w_d
                torch.cuda.empty_cache()

            del hi_ffn, d_ffn, pn_eval, pn_eval_r, y_ref, g_eval_q, sq_s
            best_tag = "sq05" if cands["sq05"][0] < cands["nosq"][0] else "nosq"
            mse_nosq, mse_sq05 = cands["nosq"][0], cands["sq05"][0]
            _, wu16, wd16, pk_u, sc_u, pk_d, sc_d = cands[best_tag]
            w_q["ffn_up"] = wu16.to(dev, dtype=torch.float32)
            w_q["ffn_down"] = wd16.to(dev, dtype=torch.float32)
            packed_layer["ffn_up"] = (pk_u, sc_u)
            packed_layer["ffn_down"] = (pk_d, sc_d)
            del cands

            for k, (pk, sc) in packed_layer.items():
                tname = f"blk.{il}.{k}.weight"
                desc = desc_by_name[tname]
                assert gp.is_trunk_w4_g256(desc), f"Non-trunk {tname}"
                assert pk.shape == (desc.rows, desc.cols // 8)
                assert sc.shape == (desc.cols // 256, desc.rows)
                assert np.all(np.isfinite(sc.astype(np.float32)))
                pb = pk.tobytes()
                sb = sc.tobytes()
                assert len(pb) == desc.data_bytes and len(sb) == desc.scale_bytes
                gp.pwrite_all(fd_wip, pb, desc.data_offset)
                gp.pwrite_all(fd_wip, sb, desc.scale_offset)
                replaced_names.add(tname)
            packed_layer.clear()

            for s0 in range(0, n_seqs, 2):
                s1 = min(s0 + 2, n_seqs)
                rb = res_buf[s0:s1].to(dev, dtype=torch.float32)
                pn = pn_buf[s0:s1].to(dev, dtype=torch.float32)
                pn_r = P.sim.h1024_transform(pn, 0, True)
                sw = F.silu(lin_rot(pn_r, w_q["ffn_gate"])) * lin_rot(pn_r, w_q["ffn_up"])
                ffn_out = lin_unrot(sw, w_q["ffn_down"], fp16_spill=True)
                calib_h[s0:s1] = (rb + ffn_out).to(torch.float16).cpu()
                del rb, pn, pn_r, sw, ffn_out
            del res_buf, pn_buf

            if eval_enabled:
                for dom in CLEAN_DOMAINS:
                    xe = eval_h[dom].to(dev, dtype=torch.float32)
                    ye = forward_eval_layer(xe, w_q, nonlin, il)
                    eval_h[dom] = ye.to(torch.float16).cpu()
                    del xe, ye

                w_q_w8 = w_q
                if not is_gdn:
                    w_q_w8 = dict(w_q)
                    for gk in ("attn_k", "attn_v", "attn_output"):
                        w_q_w8[gk] = quant_w8_row_dequant(P.sim.h1024_transform(w_bf[gk], 0, True))
                for dom in CLEAN_DOMAINS:
                    xe = eval_h_w8[dom].to(dev, dtype=torch.float32)
                    ye = forward_eval_layer(xe, w_q_w8, nonlin, il)
                    eval_h_w8[dom] = ye.to(torch.float16).cpu()
                    del xe, ye
                if not is_gdn:
                    del w_q_w8

            cal_s = time.monotonic() - t_cal
            layer_logs.append(
                {
                    "layer": il,
                    "type": "gdn" if is_gdn else "gqa",
                    "guard": best_tag,
                    "mse_nosq": mse_nosq,
                    "mse_sq05": mse_sq05,
                    "load_s": round(ld_s, 2),
                    "cal_s": round(cal_s, 2),
                }
            )
            del w_q, w_bf, nonlin
            torch.cuda.empty_cache()

            elapsed_min = (time.monotonic() - t0_all) / 60.0
            print(
                f"  [L{il:02d}/63 {'gdn' if is_gdn else 'gqa'} ld={ld_s:.1f}s cal={cal_s:.1f}s | {elapsed_min:.1f}m] "
                f"guard={best_tag} (nosq={mse_nosq:.3e} sq05={mse_sq05:.3e}) packed={len(replaced_names)}/400",
                flush=True,
            )

            if (il + 1) % 4 == 0 or il == geom.n_layers - 1:
                os.fsync(fd_wip)
                tmp = ckpt_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "next_layer": il + 1,
                        "calib_h": calib_h,
                        "eval_h": eval_h,
                        "eval_h_w8": eval_h_w8,
                        "layer_logs": layer_logs,
                        "replaced_names": sorted(replaced_names),
                    },
                    tmp,
                )
                os.replace(tmp, ckpt_path)
        os.fsync(fd_wip)
    finally:
        os.close(fd_wip)

    assert replaced_names == trunk_expected, f"Missing trunk tensors: {len(replaced_names)} vs {len(trunk_expected)}"
    del calib_h
    gc.collect()

    per_domain: Dict[str, Dict[str, Any]] = {}
    summary: Dict[str, Any] = {}
    if eval_enabled and args.eval_dir is not None:
        import decision_token_metrics as DTM  # type: ignore  # noqa: E402

        @torch.no_grad()
        def lm_head_w8_row_logits(h, w_head, out_norm):
            hn = P.sim.goss_rmsnorm(h, out_norm, eps=geom.rms_norm_eps, plus_one=False).reshape(-1, h.shape[-1])
            hn_q = act_quant_i8(hn)
            n = hn_q.shape[0]
            v = w_head.shape[0]
            logits = np.empty((n, v), dtype=np.float32)
            for i0 in range(0, n, 128):
                i1 = min(i0 + 128, n)
                logits[i0:i1] = F.linear(hn_q[i0:i1], w_head).cpu().numpy()
            return logits

        out_norm = reader.dequant("output_norm.weight", device=dev).reshape(-1)
        w_head = reader.dequant("output.weight", device=dev)
        eval_arms = {"nl4_i8_g256": eval_h, "nl4_i8_g256_plus_w8_kvo": eval_h_w8}
        per_domain = {d: {} for d in CLEAN_DOMAINS}
        for dom in CLEAN_DOMAINS:
            ids = P.S1.read_ids(dom)
            teacher, _ = DTM.read_glog(DTM.resolve_dump(args.eval_dir / f"teacher_{dom}.json"))
            for arm_name, est in eval_arms.items():
                h = est[dom][:, FIRST:, :].to(dev, dtype=torch.float32)
                cand = lm_head_w8_row_logits(h, w_head, out_norm)
                m = P.S1.metrics(teacher, cand, ids, FIRST)
                dm = DTM.stratify(teacher, cand)
                per_domain[dom][arm_name] = {
                    "kld_mean": round(float(m["kld_mean"]), 6),
                    "kld_p95": round(float(m["kld_p95"]), 6),
                    "ppl": round(float(m["ppl"]), 4),
                    "top1_pct": round(float(m["top1_agreement_pct"]), 2),
                    "severe_flip_pct": round(float(dm["overall"]["severe_flip_pct"]), 3),
                    "decision_kld_mean": round(float(dm["decision_tokens"]["kld_mean"]), 6),
                    "decision_flip_pct": round(float(dm["decision_tokens"]["flip_pct"]), 2),
                }
                del h, cand
        del w_head, out_norm
        n_nosq = sum(1 for x in layer_logs if x["guard"] == "nosq")
        n_sq05 = sum(1 for x in layer_logs if x["guard"] == "sq05")
        for arm_name in eval_arms:
            m3 = sum(per_domain[d][arm_name]["kld_mean"] for d in CLEAN_DOMAINS) / 3.0
            summary[arm_name] = {
                "mean3_kld": round(m3, 6),
                "delta_vs_v05_q8q8": round(m3 - V05_Q8Q8_PY_REF["mean3"], 6),
                "pct_vs_v05_q8q8": round(100.0 * (m3 - V05_Q8Q8_PY_REF["mean3"]) / V05_Q8Q8_PY_REF["mean3"], 2),
                "by_domain": {d: per_domain[d][arm_name]["kld_mean"] for d in CLEAN_DOMAINS},
                "mean3_top1_pct": round(sum(per_domain[d][arm_name]["top1_pct"] for d in CLEAN_DOMAINS) / 3.0, 2),
                "mean3_severe_flip_pct": round(sum(per_domain[d][arm_name]["severe_flip_pct"] for d in CLEAN_DOMAINS) / 3.0, 3),
                "guard_counts": {"nosq": n_nosq, "sq05": n_sq05},
            }

    reader.close()
    loader.close()
    torch.cuda.empty_cache()

    pack_receipt = verify_and_finalize_goss(
        base_goss,
        wip_goss,
        out_goss,
        format_version=args.format_version,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        compute_payload_sha=not args.no_payload_sha,
    )
    if ckpt_path.exists():
        ckpt_path.unlink()

    payload = {
        "wall_s": round(time.monotonic() - t0_all, 1),
        "output_goss": str(out_goss),
        "pack_receipt": pack_receipt,
        "v05_q8q8_py_ref": V05_Q8Q8_PY_REF,
        "summary": summary,
        "per_domain": per_domain,
        "layer_logs": layer_logs,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Packed NL4 container: {out_goss} ({pack_receipt['non_trunk_byte_verified']} non-trunk byte-verified)", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NL4_I8_G256 64-layer GPTQ calibrator & .goss v1/v2 packer.")
    ap.add_argument("--self-test", action="store_true", help="CPU-only pure-NumPy pack/decode bit-exactness test")
    ap.add_argument("--prep-copy-only", action="store_true", help="CPU-only base .goss copy before GPU lease")
    ap.add_argument("--bf16-dir", type=Path, default=None, help="BF16 safetensors directory")
    ap.add_argument("--base-goss", type=Path, default=None, help="Base .goss container to patch")
    ap.add_argument("--calib-bin", type=Path, default=None, help="Calibration token bin (e.g. calib_md_32x2048.bin)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    ap.add_argument("--eval-dir", type=Path, default=None, help="Optional directory containing teacher_*.json dumps")
    ap.add_argument("--calib-helpers-dir", type=Path, default=None, help="Optional directory with calibration helper modules")
    ap.add_argument("--skip-eval", action="store_true", help="Skip 3-domain KLD evaluation during calibration")
    ap.add_argument("--format-version", type=int, choices=(1, 2), default=2, help="Output .goss version (default: 2)")
    ap.add_argument("--no-payload-sha", action="store_true", help="Leave v2 payload_sha256 zeroed")
    ap.add_argument("--resume", action="store_true", help="Resume from nl4_resume_state.pt")
    args = ap.parse_args(argv)

    self_test_packing()
    if args.self_test:
        return 0

    if args.prep_copy_only:
        if args.base_goss is None or args.out_dir is None:
            ap.error("--base-goss and --out-dir are required for --prep-copy-only")
        prep_base_copy(args.base_goss, args.out_dir / "daisyrose-27b-nl4-i8-g256.goss.wip")
        return 0

    return run_calibration(args)


if __name__ == "__main__":
    raise SystemExit(main())

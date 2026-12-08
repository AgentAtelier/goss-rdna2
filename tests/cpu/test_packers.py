#!/usr/bin/env python3
"""Zero-GPU regression tests for unified packers, token_remap, .goss v1/v2, and dataset audit."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HSA_OVERRIDE_GFX_VERSION"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PACKERS_DIR = REPO_ROOT / "packers"
TOOLS_DIR = REPO_ROOT / "tools"
for p in (str(PACKERS_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_datasets  # noqa: E402
import calibrate_pack_nl4  # noqa: E402
import goss_pack  # noqa: E402
import pack_dmtp  # noqa: E402
import pack_native_mtp  # noqa: E402
import pack_w8_gqa_sidecar  # noqa: E402
import splice_goss_head  # noqa: E402
import token_remap  # noqa: E402

g_checks = 0
g_failures = 0


def check(cond: bool, msg: str) -> None:
    global g_checks, g_failures
    g_checks += 1
    if not cond:
        g_failures += 1
        print(f"  [FAIL] {msg}", file=sys.stderr)


def _write_safetensors_f32(path: Path, tensors: dict[str, np.ndarray]) -> dict[str, str]:
    header = {}
    chunks = []
    cur = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        raw = a.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [cur, cur + len(raw)],
        }
        chunks.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return {k: path.name for k in tensors}


def _make_mini_hf_dir(base_dir: Path) -> tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)
    d_model = 1024
    d_ff = 2048
    orig_v = 16
    ssm_d_state = 64
    ssm_n_group = 4
    ssm_dt_rank = 16
    ssm_d_conv = 4
    head_dim = 64
    n_heads = 2
    n_kv_heads = 1

    cfg = {
        "text_config": {
            "hidden_size": d_model,
            "intermediate_size": d_ff,
            "num_hidden_layers": 1,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": orig_v,
            "layer_types": ["linear_attention"],
            "full_attention_interval": 4,
            "linear_key_head_dim": ssm_d_state,
            "linear_num_key_heads": ssm_n_group,
            "linear_num_value_heads": ssm_dt_rank,
            "linear_conv_kernel_dim": ssm_d_conv,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000000.0},
            "rms_norm_eps": 1e-6,
        }
    }
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    q_dim_gdn = ssm_n_group * ssm_d_state
    v_dim_gdn = ssm_dt_rank * ssm_d_state
    conv_dim = 2 * q_dim_gdn + v_dim_gdn

    def rmat(rows: int, cols: int) -> np.ndarray:
        return rng.normal(0.0, 0.04, size=(rows, cols)).astype(np.float32)

    tensors = {
        "model.language_model.embed_tokens.weight": rmat(orig_v, d_model),
        "lm_head.weight": rmat(orig_v, d_model),
        "model.language_model.norm.weight": rng.normal(0.0, 0.01, size=(d_model,)).astype(np.float32),
        "model.language_model.layers.0.input_layernorm.weight": rng.normal(0.0, 0.01, size=(d_model,)).astype(np.float32),
        "model.language_model.layers.0.post_attention_layernorm.weight": rng.normal(0.0, 0.01, size=(d_model,)).astype(np.float32),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": rmat(conv_dim, d_model),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": rmat(v_dim_gdn, d_model),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": rmat(ssm_dt_rank, d_model),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": rmat(ssm_dt_rank, d_model),
        "model.language_model.layers.0.linear_attn.conv1d.weight": rng.normal(0.0, 0.02, size=(conv_dim, 1, ssm_d_conv)).astype(np.float32),
        "model.language_model.layers.0.linear_attn.A_log": rng.normal(-1.0, 0.2, size=(ssm_dt_rank,)).astype(np.float32),
        "model.language_model.layers.0.linear_attn.dt_bias": rng.normal(0.0, 0.1, size=(ssm_dt_rank,)).astype(np.float32),
        "model.language_model.layers.0.linear_attn.norm.weight": np.ones((ssm_d_state,), dtype=np.float32),
        "model.language_model.layers.0.linear_attn.out_proj.weight": rmat(d_model, v_dim_gdn),
        "model.language_model.layers.0.mlp.gate_proj.weight": rmat(d_ff, d_model),
        "model.language_model.layers.0.mlp.up_proj.weight": rmat(d_ff, d_model),
        "model.language_model.layers.0.mlp.down_proj.weight": rmat(d_model, d_ff),
    }
    wmap = _write_safetensors_f32(base_dir / "model-00001-of-00001.safetensors", tensors)
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )

    remap = np.array([0, 2, 4, 6, 8, 10, 12, 14], dtype="<u4")
    remap_path = base_dir / "remap.bin"
    token_remap.write_token_remap(remap, remap_path, orig_vocab=orig_v)
    return base_dir, remap_path


def test_token_remap(tmp: Path) -> None:
    arr = np.array([1, 5, 9, 13], dtype="<u4")
    p = tmp / "good_remap.bin"
    digest = token_remap.write_token_remap(arr, p, orig_vocab=16)
    loaded = token_remap.load_token_remap(p, orig_vocab=16, expected_sha256=digest)
    check(np.array_equal(arr, loaded), "token_remap round-trip")

    bad_mono = tmp / "bad_mono.bin"
    bad_mono.write_bytes(np.array([1, 5, 5, 9], dtype="<u4").tobytes())
    raised = False
    try:
        token_remap.load_token_remap(bad_mono, orig_vocab=16)
    except ValueError:
        raised = True
    check(raised, "token_remap rejects non-monotonic ids")

    raised_rng = False
    try:
        token_remap.load_token_remap(p, orig_vocab=10)
    except ValueError:
        raised_rng = True
    check(raised_rng, "token_remap rejects id >= orig_vocab")


def test_goss_pack_and_verify(tmp: Path) -> None:
    verify_bin = REPO_ROOT / "bin" / "goss-verify"
    check(verify_bin.is_file(), f"goss-verify exists at {verify_bin}")
    if not verify_bin.is_file():
        return

    hf_dir, remap_path = _make_mini_hf_dir(tmp / "mini_hf")

    for ver in (1, 2):
        out_goss = tmp / f"mini_v{ver}.goss"
        manifest_out = tmp / f"mini_v{ver}_pack.json"
        rc = goss_pack.main_rtn([
            "--src", str(hf_dir),
            "--out", str(out_goss),
            "--remap-file", str(remap_path),
            "--format-version", str(ver),
            "--manifest-out", str(manifest_out),
        ])
        check(rc == 0 and out_goss.is_file(), f"goss_pack v{ver} exited 0")

        v_manifest = tmp / f"mini_v{ver}_verify.json"
        res = subprocess.run(
            [str(verify_bin), str(out_goss), "--full-sha256", "--emit-manifest", str(v_manifest)],
            capture_output=True, text=True, check=False,
        )
        check(res.returncode == 0, f"goss-verify v{ver} passed:\n{res.stdout}\n{res.stderr}")
        vm = json.loads(v_manifest.read_text(encoding="utf-8"))
        check(vm["format_version"] == ver, f"goss-verify reported version {ver}")
        check(vm["trunk_encoding"] == "w4", f"goss-verify detected w4 trunk on v{ver}")

        # Verify token_remap extraction matches
        extracted = token_remap.extract_from_goss(out_goss)
        check(np.array_equal(extracted, np.array([0, 2, 4, 6, 8, 10, 12, 14], dtype="<u4")),
              f"extract_from_goss v{ver} matches remap")

    # Test NL4 self-test + v1->v2 NL4 metadata upgrade verified by goss-verify
    calibrate_pack_nl4.self_test_packing()
    wip_nl4 = tmp / "mini_nl4.wip"
    out_nl4 = tmp / "mini_nl4_v2.goss"
    calibrate_pack_nl4.prep_base_copy(tmp / "mini_v1.goss", wip_nl4)
    _hdr, specs, _rm = goss_pack.parse_goss_container(wip_nl4)
    rng = np.random.default_rng(77)
    fd = os.open(str(wip_nl4), os.O_RDWR)
    try:
        for sp in specs:
            if goss_pack.is_trunk_w4_g256(sp):
                w_fake = rng.normal(0.0, 0.05, size=(sp.rows, sp.cols)).astype(np.float32)
                pk_b, sc_b, sq = goss_pack.quantize_pack_nl4_i8_g256_np(w_fake)
                check(sq > 20.0, f"NL4 SQNR > 20 dB on {sp.name} ({sq:.2f})")
                goss_pack.pwrite_all(fd, pk_b, sp.data_offset)
                goss_pack.pwrite_all(fd, sc_b, sp.scale_offset)
        os.fsync(fd)
    finally:
        os.close(fd)

    receipt = calibrate_pack_nl4.verify_and_finalize_goss(
        tmp / "mini_v1.goss", wip_nl4, out_nl4, format_version=2, rope_dim=32
    )
    check(receipt["trunk_encoding"] == "nl4", "NL4 v2 receipt trunk_encoding == nl4")
    v_nl4 = tmp / "mini_nl4_verify.json"
    res_nl4 = subprocess.run(
        [str(verify_bin), str(out_nl4), "--full-sha256", "--emit-manifest", str(v_nl4)],
        capture_output=True, text=True, check=False,
    )
    check(res_nl4.returncode == 0, f"goss-verify NL4 v2 passed:\n{res_nl4.stdout}\n{res_nl4.stderr}")
    vm_nl4 = json.loads(v_nl4.read_text(encoding="utf-8"))
    check(vm_nl4["format_version"] == 2 and vm_nl4["trunk_encoding"] == "nl4",
          "goss-verify confirmed v2 nl4")

    # Test CPU-only head splicing (v1 W8_ROW trunk + v1 W4_H1024 head -> v2 spliced)
    hf_head_dir, remap_head_path = _make_mini_hf_dir(tmp / "mini_hf_head")
    # Copy exact output_norm.weight from mini_hf so the norm-match safety guard passes,
    # while changing trunk + lm_head weights to distinguish trunk vs head sources.
    src_sf = tmp / "mini_hf" / "model-00001-of-00001.safetensors"
    dst_sf = hf_head_dir / "model-00001-of-00001.safetensors"
    shard_src = goss_pack.SafeTensorShard(src_sf)
    try:
        norm_arr = shard_src.read_tensor_f32("model.language_model.norm.weight")
    finally:
        shard_src.close()
    shard_dst = goss_pack.SafeTensorShard(dst_sf)
    try:
        head_tensors = {
            k: shard_dst.read_tensor_f32(k)
            for k in shard_dst.header.keys()
            if k != "__metadata__"
        }
    finally:
        shard_dst.close()
    rng_h = np.random.default_rng(1337)
    head_tensors["model.language_model.norm.weight"] = norm_arr
    head_tensors["lm_head.weight"] = rng_h.normal(0.0, 0.05, size=head_tensors["lm_head.weight"].shape).astype(np.float32)
    head_tensors["model.language_model.layers.0.mlp.gate_proj.weight"] = rng_h.normal(
        0.0, 0.05, size=head_tensors["model.language_model.layers.0.mlp.gate_proj.weight"].shape
    ).astype(np.float32)
    _write_safetensors_f32(dst_sf, head_tensors)

    head_goss = tmp / "mini_head_w4h1024.goss"
    rc_h = goss_pack.main_rtn([
        "--src", str(hf_head_dir),
        "--out", str(head_goss),
        "--remap-file", str(remap_head_path),
        "--head-tier", "w4_g256",
        "--head-h1024",
        "--format-version", "1",
    ])
    check(rc_h == 0 and head_goss.is_file(), "goss_pack mini_head_w4h1024 exited 0")

    spliced_goss = tmp / "mini_spliced_v2.goss"
    rc_sp = splice_goss_head.main([
        "--trunk", str(tmp / "mini_v1.goss"),
        "--head", str(head_goss),
        "--out", str(spliced_goss),
    ])
    check(rc_sp == 0 and spliced_goss.is_file(), "splice_goss_head exited 0")

    v_sp = tmp / "mini_spliced_verify.json"
    res_sp = subprocess.run(
        [str(verify_bin), str(spliced_goss), "--full-sha256", "--emit-manifest", str(v_sp)],
        capture_output=True, text=True, check=False,
    )
    check(res_sp.returncode == 0, f"goss-verify spliced v2 passed:\n{res_sp.stdout}\n{res_sp.stderr}")
    vm_sp = json.loads(v_sp.read_text(encoding="utf-8"))
    check(vm_sp["format_version"] == 2 and vm_sp["trunk_encoding"] == "w4", "spliced v2 header verified")

    sp_hdr, sp_specs, _ = goss_pack.parse_goss_container(spliced_goss)
    t_hdr, t_specs, _ = goss_pack.parse_goss_container(tmp / "mini_v1.goss")
    h_hdr, h_specs, _ = goss_pack.parse_goss_container(head_goss)
    check(sp_hdr["head_tier"] == goss_pack.TIER_W4_G256, "spliced header head_tier == W4_G256")
    check((sp_hdr["head_flags"] & goss_pack.GOSS_FLAG_H1024_ROTATED) != 0, "spliced header head_flags has H1024")

    t_map = {s.name: s for s in t_specs}
    h_map = {s.name: s for s in h_specs}
    for sp in sp_specs:
        got_raw = splice_goss_head._read_tensor_raw(spliced_goss, sp)
        if sp.name == "output.weight":
            exp_raw = splice_goss_head._read_tensor_raw(head_goss, h_map[sp.name])
            check(got_raw == exp_raw, "spliced output.weight matches --head bit-for-bit")
        else:
            exp_raw = splice_goss_head._read_tensor_raw(tmp / "mini_v1.goss", t_map[sp.name])
            check(got_raw == exp_raw, f"spliced {sp.name} matches --trunk bit-for-bit")

    # Mutate output_norm.weight in a copy of head_goss and confirm splice refuses
    bad_head = tmp / "mini_bad_norm.goss"
    bad_head.write_bytes(head_goss.read_bytes())
    norm_sp = h_map["output_norm.weight"]
    fd_bad = os.open(str(bad_head), os.O_RDWR)
    try:
        orig_bytes = os.pread(fd_bad, 4, norm_sp.data_offset)
        flipped = bytes([b ^ 0xFF for b in orig_bytes])
        goss_pack.pwrite_all(fd_bad, flipped, norm_sp.data_offset)
    finally:
        os.close(fd_bad)

    bad_out = tmp / "should_not_exist.goss"
    res_bad = subprocess.run(
        [
            sys.executable, str(PACKERS_DIR / "splice_goss_head.py"),
            "--trunk", str(tmp / "mini_v1.goss"),
            "--head", str(bad_head),
            "--out", str(bad_out),
        ],
        capture_output=True, text=True, check=False,
    )
    check(res_bad.returncode != 0 and not bad_out.exists(), "splice rejects mismatched output_norm.weight")


def test_quantizers_and_dataset_audit() -> None:
    rng = np.random.default_rng(999)
    w = rng.normal(0.0, 0.05, size=(128, 1024)).astype(np.float32)

    _pb_nl4, _sb_nl4, sq_nl4 = pack_native_mtp.quantize_pack_nl4_i8_g256(w)
    check(sq_nl4 > 20.0, f"Pure-NumPy NL4 SQNR > 20 dB (got {sq_nl4:.2f})")

    _q_w8, _d_w8, sq_w8 = pack_w8_gqa_sidecar.quantize_w8_row_h1024(w)
    check(sq_w8 > 40.0, f"Pure-NumPy W8_ROW H1024 SQNR > 40 dB (got {sq_w8:.2f})")

    _pb_w4, _sb_w4, sq_w4 = pack_dmtp.quantize_pack_w4_g256(w)
    check(sq_w4 > 19.0, f"Pure-NumPy W4_G256 SQNR > 19 dB (got {sq_w4:.2f})")
    check(sq_nl4 > sq_w4, f"NL4 Gaussian SQNR ({sq_nl4:.2f}) > uniform W4 ({sq_w4:.2f})")

    check(audit_datasets.is_quarantined_ruler("needle_128k_kld"), "quarantine detects needle_128k_kld")
    check(audit_datasets.is_quarantined_ruler("json_real_2k"), "quarantine detects json_real_2k")
    check(not audit_datasets.is_quarantined_ruler("corpus_ext_131k"), "quarantine allows corpus_ext_131k")

    seq_a = [np.arange(100, dtype="<i4")]
    seq_b = [np.arange(500, 600, dtype="<i4")]
    check(audit_datasets.compute_16gram_overlap(seq_a, seq_b) == 0, "disjoint 16-gram overlap == 0")
    seq_c = [np.concatenate([np.arange(500, 540, dtype="<i4"), np.arange(10, 26, dtype="<i4")])]
    check(audit_datasets.compute_16gram_overlap(seq_a, seq_c) == 1, "injected 16-gram overlap caught")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="goss-packers-test-") as td:
        tmp = Path(td)
        test_token_remap(tmp)
        test_goss_pack_and_verify(tmp)
        test_quantizers_and_dataset_audit()
    print(f"[{'PASS' if g_failures == 0 else 'FAIL'}] test_packers: {g_checks} check(s), {g_failures} failure(s)")
    return 0 if g_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

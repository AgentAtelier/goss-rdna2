#!/usr/bin/env python3
"""Pure-CPU unit and hygiene tests for the unified eval suite (`eval/`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPTS = REPO_ROOT / "eval" / "scripts"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))

import eval_stats  # noqa: E402
import run_gpqa_diamond  # noqa: E402
import run_http_throughput  # noqa: E402
import run_humaneval  # noqa: E402
import telemetry  # noqa: E402

CPU_ENV = {
    **os.environ,
    "ROCR_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "CUDA_VISIBLE_DEVICES": "",
    "HSA_OVERRIDE_GFX_VERSION": "",
}


def test_eval_stats() -> None:
    lo, hi = eval_stats.wilson_ci(161, 164)
    assert 0.94 < lo < 0.96 and 0.99 < hi <= 1.0, (lo, hi)
    p_eq = eval_stats.mcnemar_exact(0, 0)
    assert p_eq == 1.0
    p_sig = eval_stats.mcnemar_exact(12, 1)
    assert 0.0 < p_sig < 0.005, p_sig

    mean_d, b_lo, b_hi = eval_stats.paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0])
    assert abs(mean_d - 1.0) < 1e-9 and abs(b_lo - 1.0) < 1e-9 and abs(b_hi - 1.0) < 1e-9

    try:
        eval_stats.require_key({"a": 1}, "b", "unit")
        raise AssertionError("require_key should have raised")
    except KeyError:
        pass

    for bad in ("needle_128k_kld", "json_real_2k", "math_cot_2k", "code24", "corpus_64k_v1"):
        assert eval_stats.is_quarantined_ruler(bad), bad
        try:
            eval_stats.assert_not_quarantined(bad, "unit")
            raise AssertionError(f"quarantined ruler {bad} was not rejected")
        except ValueError:
            pass
    assert not eval_stats.is_quarantined_ruler("corpus_ext_131k")


def test_goss_eval_dry_run_and_neg_ctrls() -> None:
    goss_eval = REPO_ROOT / "bin" / "goss-eval"
    assert goss_eval.is_file(), f"Missing {goss_eval}"

    w4_model = REPO_ROOT / "models" / "trunks" / "daisyrose-27b-w4h1024-p1g.goss"
    nl4_model = REPO_ROOT / "models" / "trunks" / "daisyrose-27b-nl4-i8-g256-p1g.goss"
    if w4_model.is_file():
        with tempfile.TemporaryDirectory() as tmpd:
            jpath = Path(tmpd) / "dry.json"
            proc = subprocess.run(
                [str(goss_eval), "--model", str(w4_model), "--trunk", "auto", "--dry-run", "--json-out", str(jpath)],
                env=CPU_ENV, text=True, capture_output=True, check=True,
            )
            assert "ok=true" in proc.stdout and "trunk=w4" in proc.stdout, proc.stdout
            data = json.loads(jpath.read_text(encoding="utf-8"))
            assert data["ok"] is True and data["conditions"]["trunk"] == "w4"

            # Negative control: mismatched trunk rejected
            neg_trunk = subprocess.run(
                [str(goss_eval), "--model", str(w4_model), "--trunk", "nl4", "--dry-run"],
                env=CPU_ENV, text=True, capture_output=True,
            )
            assert neg_trunk.returncode != 0, "Expected trunk mismatch failure"

    if nl4_model.is_file():
        proc = subprocess.run(
            [str(goss_eval), "--model", str(nl4_model), "--trunk", "nl4", "--dry-run"],
            env=CPU_ENV, text=True, capture_output=True, check=True,
        )
        assert "ok=true" in proc.stdout and "trunk=nl4" in proc.stdout, proc.stdout

    # Negative control: quarantined domain rejected at CLI parse time
    neg_q = subprocess.run(
        [str(goss_eval), "--model", str(w4_model), "--kld-2k", "--domain", "json_real_2k:a.csv:b.f32", "--dry-run"],
        env=CPU_ENV, text=True, capture_output=True,
    )
    assert neg_q.returncode != 0 and "Quarantined" in (neg_q.stderr + neg_q.stdout), neg_q.stderr


def test_python_harnesses_and_telemetry() -> None:
    # HumanEval extractor fixture
    prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Add.\"\"\"\n"
    code = run_humaneval.extract_python_code("thinking</think>\n```python\n    return a + b\n```", prompt, "add")
    ok, err = run_humaneval.execute_humaneval_test(code, "def check(fn):\n    assert fn(2, 3) == 5\n", "add")
    assert ok, err

    # GPQA extractor fixtures (including adversarial prose rejection)
    assert run_gpqa_diamond.extract_choice_with_tier("Reasoning</think>\nAnswer: B") == ("B", "answer_colon")
    assert run_gpqa_diamond.extract_choice_with_tier("Result \\boxed{D}") == ("D", "boxed")
    assert run_gpqa_diamond.extract_choice_with_tier("Option C looks tempting, wait Option B matches 2x.\nTherefore B") == ("B", "tail_fallback")
    assert run_gpqa_diamond.extract_choice_with_tier("Option A is wrong, unlike B or C, so I am unsure.") == (None, "none")
    assert run_gpqa_diamond.extract_choice("No answer here") is None

    # Run manifest resume & overwrite guards
    with tempfile.TemporaryDirectory() as tmpd:
        out_d = Path(tmpd)
        m1 = {
            "benchmark": "test",
            "limit": 30,
            "temperature": 0.0,
            "server": {"model": "m.goss", "model_payload_sha256": "aaa", "pool_tokens": 65536},
        }
        m_ext = {**m1, "limit": 100}
        m_full = {**m1, "limit": 0}
        m_bad_sha = {**m1, "limit": 0, "server": {**m1["server"], "model_payload_sha256": "bbb"}}
        eval_stats.verify_or_write_run_manifest(out_d, m1, resume=False)
        (out_d / "responses.jsonl").write_text('{"idx": 0}\n', encoding="utf-8")

        # Non-resumed run in non-empty directory refused
        try:
            eval_stats.verify_or_write_run_manifest(out_d, m1, resume=False)
            raise AssertionError("Non-resumed run with existing responses should fail")
        except ValueError:
            pass

        # Extending limit 30 -> 100 -> 0 (full) succeeds and updates manifest
        eval_stats.verify_or_write_run_manifest(out_d, m_ext, resume=True)
        eval_stats.verify_or_write_run_manifest(out_d, m_full, resume=True)
        assert json.loads((out_d / "run_manifest.json").read_text())["limit"] == 0

        # Shrinking full (0) -> 30 refused
        try:
            eval_stats.verify_or_write_run_manifest(out_d, m1, resume=True)
            raise AssertionError("Shrinking limit on resume should have failed")
        except ValueError:
            pass

        # Changed model SHA refused
        try:
            eval_stats.verify_or_write_run_manifest(out_d, m_bad_sha, resume=True)
            raise AssertionError("Mismatched payload SHA on resume should have failed")
        except ValueError:
            pass

        # Missing manifest refused when responses exist
        (out_d / "run_manifest.json").unlink()
        try:
            eval_stats.verify_or_write_run_manifest(out_d, m1, resume=True)
            raise AssertionError("Missing run_manifest.json should fail --resume")
        except ValueError:
            pass

    # Aggregate throughput helper
    agg = eval_stats.aggregate_throughput([
        {"completion_tokens": 100, "decode_tok_s": 100.0, "wall_s": 1.25},
        {"completion_tokens": 200, "decode_tok_s": 50.0, "wall_s": 4.75},
    ])
    assert agg["total_completion_tokens"] == 300
    assert agg["aggregate_decode_tok_s"] == 60.0 and agg["aggregate_wall_tok_s"] == 50.0

    # HumanEval refuses live run without --allow-unsafe-code-exec
    he_proc = subprocess.run(
        [sys.executable, str(EVAL_SCRIPTS / "run_humaneval.py"), "--limit", "1"],
        env={k: v for k, v in CPU_ENV.items() if k != "GOSS_ALLOW_UNSAFE_CODE_EXEC"},
        text=True,
        capture_output=True,
    )
    assert he_proc.returncode != 0 and "allow-unsafe-code-exec" in (he_proc.stderr + he_proc.stdout)

    # HTTP throughput strict parser
    good_resp = {
        "choices": [{"message": {"content": "hello", "reasoning_content": "hmm"}, "finish_reason": "stop"}],
        "timings": {"decode_tok_s": 100.5, "spec_tau": 3.5, "prompt_per_second": 800.0, "thinking_tokens": 4},
        "usage": {"prompt_tokens": 10, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 0}},
    }
    rec = run_http_throughput.parse_response_record("a4", "decode", 0, "code", good_resp, 0.25)
    assert rec["decode_tok_s"] == 100.5 and rec["spec_tau"] == 3.5
    bad_resp = {**good_resp, "timings": {"spec_tau": 3.5}}
    try:
        run_http_throughput.parse_response_record("a4", "decode", 0, "code", bad_resp, 0.25)
        raise AssertionError("parse_response_record should reject missing decode_tok_s")
    except KeyError:
        pass

    # Telemetry CSV summarizer
    with tempfile.TemporaryDirectory() as tmpd:
        csv_p = Path(tmpd) / "tel.csv"
        csv_p.write_text(
            "ts_s,sclk_mhz,power_w,power_cap_w,temp_edge_c,temp_junction_c,vram_used_bytes,gtt_used_bytes\n"
            "0.0,2320.0,190.0,197.0,62.0,84.0,1000,2000\n"
            "0.2,2320.0,196.0,197.0,65.0,88.0,2000,2000\n",
            encoding="utf-8",
        )
        s = telemetry.summarize_csv(csv_p)
        assert s["power_cap_w"] == 197.0 and s["gtt_delta_bytes"] == 0 and s["temp_junction_max_c"] == 88.0


def test_no_hardcoded_machine_paths() -> None:
    forbidden = ("/" + "home/mrg", "../goss2", "../experiments")
    eval_dir = REPO_ROOT / "eval"
    for p in eval_dir.rglob("*"):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            assert pat not in txt, f"Forbidden hardcoded path {pat!r} found in {p}"


def main() -> int:
    test_eval_stats()
    test_goss_eval_dry_run_and_neg_ctrls()
    test_python_harnesses_and_telemetry()
    test_no_hardcoded_machine_paths()
    print("[PASS] test_eval_suite: all CPU unit, dry-run, negative-control, and path-hygiene checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""HumanEval (openai/openai_humaneval, 164 tasks) runner & verifier for goss-server."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_stats import (  # noqa: E402
    aggregate_throughput,
    fetch_server_identity,
    require_key,
    verify_or_write_run_manifest,
    wilson_ci,
)

DATASET_NAME = "openai/openai_humaneval"
EXPECTED_COUNT = 164
CLOSE_TAG = "</think>"


def extract_python_code(raw_content: str, prompt: str, entry_point: str) -> str:
    """Extract executable Python completion from assistant message content."""
    text = raw_content.strip()
    if CLOSE_TAG in text:
        text = text.rsplit(CLOSE_TAG, 1)[-1].strip()

    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced[-1].rstrip() if fenced else text
    candidate = candidate.strip("`\n\r")
    def_pat = re.compile(rf"^def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)
    if def_pat.search(candidate):
        m_prompt = def_pat.search(prompt)
        preamble = prompt[: m_prompt.start()].rstrip() if m_prompt else ""
        if preamble and preamble.splitlines()[0].strip() not in candidate:
            return preamble + "\n\n" + candidate + "\n"
        return candidate + "\n"

    lines = candidate.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        if len(lines) > 1 and lines[1].startswith((" ", "\t")):
            lines[0] = "    " + lines[0]
            candidate = "\n".join(lines)
        else:
            candidate = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    return prompt.rstrip() + "\n" + candidate + "\n"


def _apply_child_rlimits(cpu_seconds: int = 12) -> None:
    """Best-effort runaway-process guard (NOT an OS/filesystem/network security sandbox)."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except Exception:
        pass


def execute_humaneval_test(
    code: str, test_code: str, entry_point: str, timeout_s: float = 10.0
) -> tuple[bool, str]:
    """Execute model-generated Python in an isolated-mode subprocess with a timeout.

    Warning: `python3 -I` + temporary cwd + resource limits do NOT provide OS,
    filesystem, or network sandboxing. Run untrusted completions inside a container or VM.
    """
    program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="he_exec_") as tmpd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-"],
                input=program,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                cwd=tmpd,
                preexec_fn=_apply_child_rlimits if os.name == "posix" else None,
            )
            if proc.returncode == 0:
                return True, ""
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return False, err[-400:]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired"


def run_check_only() -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split="test")
    assert len(ds) == EXPECTED_COUNT, f"Expected {EXPECTED_COUNT}, got {len(ds)}"

    t0 = time.monotonic()
    for item in ds:
        full_code = item["prompt"] + item["canonical_solution"]
        ok, err = execute_humaneval_test(full_code, item["test"], item["entry_point"])
        assert ok, f"Canonical solution failed on {item['task_id']}: {err}"

    row0 = ds[0]
    bad_code = extract_python_code("    return None", row0["prompt"], row0["entry_point"])
    ok_bad, _ = execute_humaneval_test(bad_code, row0["test"], row0["entry_point"])
    assert not ok_bad, "Broken solution unexpectedly passed"

    fenced_resp = (
        "Here is the solution:\n```python\n"
        + row0["prompt"]
        + row0["canonical_solution"]
        + "\n```\n"
    )
    ext1 = extract_python_code(fenced_resp, row0["prompt"], row0["entry_point"])
    ok1, err1 = execute_humaneval_test(ext1, row0["test"], row0["entry_point"])
    assert ok1, f"Fenced extraction failed: {err1}"

    body_resp = "```python\n" + row0["canonical_solution"] + "\n```"
    ext2 = extract_python_code(body_resp, row0["prompt"], row0["entry_point"])
    ok2, err2 = execute_humaneval_test(ext2, row0["test"], row0["entry_point"])
    assert ok2, f"Body-only extraction failed: {err2}"

    raw_resp = "thinking</think>\n```python\n" + row0["canonical_solution"] + "\n```"
    ext3 = extract_python_code(raw_resp, row0["prompt"], row0["entry_point"])
    ok3, err3 = execute_humaneval_test(ext3, row0["test"], row0["entry_point"])
    assert ok3, f"Raw </think> extraction failed: {err3}"

    dt = time.monotonic() - t0
    print(f"[PASS] HumanEval --check-only: {len(ds)}/{EXPECTED_COUNT} canonical pass, failure & extractor fixtures pass ({dt:.2f}s)")
    return 0


def post_chat(url: str, payload: dict, timeout_s: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def run_eval(args: argparse.Namespace) -> int:
    if not (args.allow_unsafe_code_exec or os.environ.get("GOSS_ALLOW_UNSAFE_CODE_EXEC") == "1"):
        raise SystemExit(
            "[fatal] Refusing to execute arbitrary model-generated Python without explicit acknowledgement.\n"
            "execute_humaneval_test() uses `python3 -I`, a temporary directory, timeout, and POSIX rlimits,\n"
            "which do NOT provide OS, filesystem, or network sandboxing. Run inside an isolated container or VM\n"
            "and pass --allow-unsafe-code-exec (or set GOSS_ALLOW_UNSAFE_CODE_EXEC=1)."
        )

    from datasets import load_dataset

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp_path = out_dir / "responses.jsonl"
    ds = list(load_dataset(DATASET_NAME, split="test"))
    assert len(ds) == EXPECTED_COUNT
    if args.limit > 0:
        ds = ds[: args.limit]

    base_url = args.url or f"http://127.0.0.1:{args.port}"
    server_identity = fetch_server_identity(base_url)
    manifest = {
        "benchmark": "openai/openai_humaneval",
        "dataset_name": DATASET_NAME,
        "dataset_count": EXPECTED_COUNT,
        "limit": args.limit,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "thinking_budget": args.thinking_budget,
        "server": server_identity,
    }
    verify_or_write_run_manifest(out_dir, manifest, resume=args.resume)

    done: Dict[str, dict] = {}
    if args.resume and resp_path.is_file():
        for line in resp_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["task_id"]] = rec

    t_all = time.monotonic()
    with open(resp_path, "a", encoding="utf-8") as outf:
        for idx, item in enumerate(ds):
            tid = item["task_id"]
            if tid in done:
                continue
            payload = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an expert Python programmer. Complete the given Python function cleanly "
                            "and return the complete function inside a single ```python code block."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Complete the following Python function:\n\n```python\n{item['prompt']}```",
                    },
                ],
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            if args.thinking_budget is not None:
                payload["thinking_budget"] = args.thinking_budget
            t0 = time.monotonic()
            resp = post_chat(base_url, payload, args.timeout)
            wall_s = time.monotonic() - t0
            ch = require_key(resp, "choices", tid)[0]
            msg = require_key(ch, "message", tid)
            content = msg.get("content")
            if content is None:
                raise KeyError(f"Missing message.content for {tid}")
            reasoning = msg.get("reasoning_content") or ""
            timings = require_key(resp, "timings", tid)
            usage = require_key(resp, "usage", tid)

            code = extract_python_code(content, item["prompt"], item["entry_point"])
            passed, err = execute_humaneval_test(code, item["test"], item["entry_point"])
            rec = {
                "idx": idx,
                "task_id": tid,
                "entry_point": item["entry_point"],
                "passed": passed,
                "error": err,
                "finish_reason": require_key(ch, "finish_reason", tid),
                "budget_hit": bool(require_key(timings, "thinking_budget_hit", tid)),
                "completion_tokens": int(require_key(usage, "completion_tokens", tid)),
                "thinking_tokens": int(require_key(timings, "thinking_tokens", tid)),
                "decode_tok_s": float(require_key(timings, "decode_tok_s", tid)),
                "spec_tau": float(require_key(timings, "spec_tau", tid)),
                "sam_hits": int(require_key(timings, "sam_hits", tid)),
                "wall_s": round(wall_s, 3),
                "content": content,
                "reasoning_chars": len(reasoning),
                "extracted_code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()[:16],
            }
            done[tid] = rec
            outf.write(json.dumps(rec) + "\n")
            outf.flush()
            if (idx + 1) % 10 == 0 or idx + 1 == len(ds) or not passed:
                n_done = len(done)
                n_pass = sum(1 for r in done.values() if r["passed"])
                print(
                    f"[HumanEval {idx+1:3d}/{len(ds)}] {tid} pass={passed} "
                    f"running={n_pass}/{n_done} ({100.0*n_pass/n_done:.1f}%) "
                    f"toks={rec['completion_tokens']} rate={rec['decode_tok_s']:.1f} tok/s tau={rec['spec_tau']:.2f}",
                    flush=True,
                )

    recs = [done[it["task_id"]] for it in ds if it["task_id"] in done]
    n_tot = len(recs)
    n_pass = sum(1 for r in recs if r["passed"])
    ci_lo, ci_hi = wilson_ci(n_pass, n_tot) if n_tot else (0.0, 0.0)
    dec_rates = [r["decode_tok_s"] for r in recs if r["decode_tok_s"] > 0]
    taus = [r["spec_tau"] for r in recs if r["spec_tau"] > 0]
    agg = aggregate_throughput(recs)
    summary = {
        "benchmark": "openai/openai_humaneval",
        "total": n_tot,
        "expected_total": len(ds),
        "passed": n_pass,
        "pass_at_1": (n_pass / n_tot) if n_tot else 0.0,
        "pass_at_1_pct": (100.0 * n_pass / n_tot) if n_tot else 0.0,
        "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "thinking_budget_hits": sum(1 for r in recs if r["budget_hit"]),
        "finish_length": sum(1 for r in recs if r["finish_reason"] == "length"),
        "mean_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in recs), 1) if recs else 0.0,
        "total_completion_tokens": agg["total_completion_tokens"],
        "mean_decode_tok_s": round(statistics.mean(dec_rates), 2) if dec_rates else 0.0,
        "median_decode_tok_s": round(statistics.median(dec_rates), 2) if dec_rates else 0.0,
        "aggregate_decode_tok_s": agg["aggregate_decode_tok_s"],
        "aggregate_wall_tok_s": agg["aggregate_wall_tok_s"],
        "mean_spec_tau": round(statistics.mean(taus), 3) if taus else 0.0,
        "total_sam_hits": sum(r["sam_hits"] for r in recs),
        "wall_s": round(time.monotonic() - t_all, 2),
        "failed_task_ids": [r["task_id"] for r in recs if not r["passed"]],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0 if n_tot == len(ds) else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--url", default=None)
    ap.add_argument("--out", default="results/humaneval")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--allow-unsafe-code-exec",
        action="store_true",
        help="Required to execute model-generated Python (no OS/network/FS sandbox; run inside a container/VM).",
    )
    args = ap.parse_args()
    if args.check_only:
        return run_check_only()
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""GPQA Diamond runner & scorer for goss-server.

Uses Hugging Face dataset `fingertap/GPQA-Diamond` (`test` split, 198 questions,
pre-formatted multiple-choice items with A/B/C/D options and letter answer labels),
a derivative of `Idavidrein/gpqa`.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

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

DATASET_NAME = "fingertap/GPQA-Diamond"
EXPECTED_COUNT = 198
CLOSE_TAG = "</think>"


def extract_choice_with_tier(raw_content: str) -> Tuple[Optional[str], str]:
    """Extract A/B/C/D answer choice and return `(choice, extractor_tier)`."""
    text = raw_content.strip()
    if CLOSE_TAG in text:
        text = text.rsplit(CLOSE_TAG, 1)[-1].strip()
    if not text:
        return None, "none"

    m_all = re.findall(r"(?i)\bAnswer\s*[:\-]\s*\(?([A-D])\)?(?!\w)", text)
    if m_all:
        return m_all[-1].upper(), "answer_colon"

    m_box = re.findall(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", text, flags=re.IGNORECASE)
    if m_box:
        return m_box[-1].upper(), "boxed"

    m_final = re.findall(r"(?i)final\s+answer[^A-D\n]{0,30}\(?([A-D])\)?(?!\w)", text)
    if m_final:
        return m_final[-1].upper(), "final_answer"

    # Tightened fallback: only accept the last non-empty line if it is a standalone
    # letter or ends with an explicit conclusion phrase (avoid picking letters from
    # prose discussing multiple options).
    last_para = [p.strip() for p in text.splitlines() if p.strip()]
    if last_para:
        tail = last_para[-1]
        m_standalone = re.match(r"^[\*\(\[]*\s*([A-D])\s*[\)\]\*\.!]*$", tail)
        if m_standalone:
            return m_standalone.group(1).upper(), "tail_fallback"
        m_conc = re.search(
            r"(?i)(?:therefore|thus|hence|so|choose|select|option|choice)\s+(?:is\s+)?[\*\(\[]*([A-D])[\)\]\*]*\s*\.?\s*$",
            tail,
        )
        if m_conc:
            return m_conc.group(1).upper(), "tail_fallback"
    return None, "none"


def extract_choice(raw_content: str) -> Optional[str]:
    """Extract A/B/C/D answer choice in strict priority order."""
    choice, _tier = extract_choice_with_tier(raw_content)
    return choice


def run_check_only() -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split="test")
    assert len(ds) == EXPECTED_COUNT, f"Expected {EXPECTED_COUNT}, got {len(ds)}"
    for i, item in enumerate(ds):
        ans = str(item["answer"]).strip()
        assert ans in {"A", "B", "C", "D"}, f"Bad gold answer at idx {i}: {ans!r}"
        assert len(item["question"].strip()) > 10, f"Empty question at idx {i}"

    assert extract_choice_with_tier("We compute the barrier height.\n\nAnswer: C") == ("C", "answer_colon")
    assert extract_choice_with_tier("After eliminating A, B, and D:\nAnswer: (b)") == ("B", "answer_colon")
    assert extract_choice_with_tier("Therefore the result is \\boxed{D}.") == ("D", "boxed")
    assert extract_choice_with_tier("Wait final answer: (A)") == ("A", "final_answer")
    assert extract_choice_with_tier("My final answer is D.") == ("D", "final_answer")
    assert extract_choice_with_tier("Option C looks tempting, wait Option B matches 2x.\nTherefore B") == ("B", "tail_fallback")
    assert extract_choice_with_tier("Some prose before </think>Answer: A") == ("A", "answer_colon")
    assert extract_choice_with_tier("Incomplete thinking with no answer") == (None, "none")
    # Adversarial prose discussing options without a clear selection must not match
    assert extract_choice_with_tier("Option A looks tempting, unlike B or C, so neither is clearly right.") == (None, "none")
    assert extract_choice_with_tier("We rule out D and compare A against B in detail.") == (None, "none")

    print(f"[PASS] GPQA Diamond --check-only: {len(ds)}/{EXPECTED_COUNT} valid questions + 10 extractor fixtures")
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
        "benchmark": "fingertap/GPQA-Diamond",
        "dataset_name": DATASET_NAME,
        "dataset_split": "test",
        "dataset_count": EXPECTED_COUNT,
        "limit": args.limit,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "max_tokens": args.max_tokens,
        "thinking_budget": args.thinking_budget,
        "server": server_identity,
    }
    verify_or_write_run_manifest(out_dir, manifest, resume=args.resume)

    done: Dict[int, dict] = {}
    if args.resume and resp_path.is_file():
        for line in resp_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[int(rec["idx"])] = rec

    t_all = time.monotonic()
    with open(resp_path, "a", encoding="utf-8") as outf:
        for idx, item in enumerate(ds):
            if idx in done:
                continue
            payload = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a PhD-level scientist. Solve the multiple-choice question carefully "
                            "and end your final response with a line of the exact form: Answer: X "
                            "(where X is A, B, C, or D)."
                        ),
                    },
                    {"role": "user", "content": item["question"]},
                ],
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "seed": 42 + idx,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            if args.thinking_budget is not None:
                payload["thinking_budget"] = args.thinking_budget
            t0 = time.monotonic()
            resp = post_chat(base_url, payload, args.timeout)
            wall_s = time.monotonic() - t0
            ch = require_key(resp, "choices", f"gpqa:{idx}")[0]
            msg = require_key(ch, "message", f"gpqa:{idx}")
            content = msg.get("content")
            if content is None:
                raise KeyError(f"Missing message.content for gpqa:{idx}")
            reasoning = msg.get("reasoning_content") or ""
            timings = require_key(resp, "timings", f"gpqa:{idx}")
            usage = require_key(resp, "usage", f"gpqa:{idx}")

            pred, tier = extract_choice_with_tier(content)
            gold = str(item["answer"]).strip().upper()
            correct = (pred == gold)
            rec = {
                "idx": idx,
                "gold": gold,
                "extracted": pred,
                "extractor_tier": tier,
                "correct": correct,
                "finish_reason": require_key(ch, "finish_reason", f"gpqa:{idx}"),
                "budget_hit": bool(require_key(timings, "thinking_budget_hit", f"gpqa:{idx}")),
                "completion_tokens": int(require_key(usage, "completion_tokens", f"gpqa:{idx}")),
                "thinking_tokens": int(require_key(timings, "thinking_tokens", f"gpqa:{idx}")),
                "decode_tok_s": float(require_key(timings, "decode_tok_s", f"gpqa:{idx}")),
                "spec_tau": float(require_key(timings, "spec_tau", f"gpqa:{idx}")),
                "sam_hits": int(require_key(timings, "sam_hits", f"gpqa:{idx}")),
                "wall_s": round(wall_s, 3),
                "content": content,
                "reasoning_chars": len(reasoning),
            }
            done[idx] = rec
            outf.write(json.dumps(rec) + "\n")
            outf.flush()
            if (idx + 1) % 10 == 0 or idx + 1 == len(ds):
                n_done = len(done)
                n_cor = sum(1 for r in done.values() if r["correct"])
                print(
                    f"[GPQA {idx+1:3d}/{len(ds)}] running={n_cor}/{n_done} ({100.0*n_cor/n_done:.2f}%) "
                    f"last={pred}/{gold} toks={rec['completion_tokens']} rate={rec['decode_tok_s']:.1f} tok/s "
                    f"tau={rec['spec_tau']:.2f} budget_hit={rec['budget_hit']}",
                    flush=True,
                )

    recs = [done[i] for i in range(len(ds)) if i in done]
    n_tot = len(recs)
    n_cor = sum(1 for r in recs if r["correct"])
    ci_lo, ci_hi = wilson_ci(n_cor, n_tot) if n_tot else (0.0, 0.0)
    nat = [r for r in recs if not r["budget_hit"]]
    bud = [r for r in recs if r["budget_hit"]]
    dec_rates = [r["decode_tok_s"] for r in recs if r["decode_tok_s"] > 0]
    taus = [r["spec_tau"] for r in recs if r["spec_tau"] > 0]
    agg = aggregate_throughput(recs)
    tier_counts: Dict[str, int] = {}
    for r in recs:
        t_name = str(r.get("extractor_tier", "unknown"))
        tier_counts[t_name] = tier_counts.get(t_name, 0) + 1
    summary = {
        "benchmark": "fingertap/GPQA-Diamond",
        "upstream_source": "Idavidrein/gpqa (pre-formatted A-D derivative)",
        "dataset_split": "test",
        "total": n_tot,
        "expected_total": len(ds),
        "full_dataset_total": EXPECTED_COUNT,
        "correct": n_cor,
        "accuracy": (n_cor / n_tot) if n_tot else 0.0,
        "accuracy_pct": (100.0 * n_cor / n_tot) if n_tot else 0.0,
        "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "parse_failures": sum(1 for r in recs if r["extracted"] is None),
        "fallback_extractions": tier_counts.get("tail_fallback", 0),
        "extractor_tier_counts": tier_counts,
        "natural_closed_count": len(nat),
        "natural_closed_correct": sum(1 for r in nat if r["correct"]),
        "budget_hit_count": len(bud),
        "budget_hit_correct": sum(1 for r in bud if r["correct"]),
        "finish_length": sum(1 for r in recs if r["finish_reason"] == "length"),
        "mean_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in recs), 1) if recs else 0.0,
        "total_completion_tokens": agg["total_completion_tokens"],
        "mean_thinking_tokens": round(statistics.mean(r["thinking_tokens"] for r in recs), 1) if recs else 0.0,
        "mean_decode_tok_s": round(statistics.mean(dec_rates), 2) if dec_rates else 0.0,
        "median_decode_tok_s": round(statistics.median(dec_rates), 2) if dec_rates else 0.0,
        "aggregate_decode_tok_s": agg["aggregate_decode_tok_s"],
        "aggregate_wall_tok_s": agg["aggregate_wall_tok_s"],
        "mean_spec_tau": round(statistics.mean(taus), 3) if taus else 0.0,
        "total_sam_hits": sum(r["sam_hits"] for r in recs),
        "wall_s": round(time.monotonic() - t_all, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0 if n_tot == len(ds) else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--url", default=None)
    ap.add_argument("--out", default="results/gpqa")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--thinking-budget", type=int, default=None)
    args = ap.parse_args()
    if args.check_only:
        return run_check_only()
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

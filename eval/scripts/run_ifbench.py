#!/usr/bin/env python3
"""IFBench (allenai/IFBench_test, 300 prompts) runner & official verifier for goss-server."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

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

EXPECTED_SHA256 = "6fdd5e7802f23cb1fdd62f3b03bb027738c302c1644d04ec17319aa2d955ca68"
EXPECTED_COUNT = 300
CLOSE_TAG = "</think>"


def resolve_ifbench_paths(ifbench_dir_arg: str) -> tuple[Path, Path, Path]:
    raw = ifbench_dir_arg or os.environ.get("IFBENCH_DIR", "")
    if not raw:
        raise SystemExit("[fatal] Pass --ifbench-dir or set IFBENCH_DIR")
    base = Path(raw).resolve()
    repo = base / "repo"
    dataset = base / "dataset" / "IFBench_test.jsonl"
    nltk_data = base / "nltk_data"
    if not repo.is_dir():
        raise SystemExit(f"[fatal] IFBench repo not found at {repo}")
    if not dataset.is_file():
        raise SystemExit(f"[fatal] IFBench dataset not found at {dataset}")
    os.environ.setdefault("NLTK_DATA", str(nltk_data))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo, dataset, nltk_data


def load_records(dataset: Path) -> List[Dict[str, Any]]:
    raw = dataset.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_SHA256, f"Dataset SHA256 mismatch: {sha} != {EXPECTED_SHA256}"
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: int(r["key"]))
    assert len(rows) == EXPECTED_COUNT, f"Expected {EXPECTED_COUNT}, got {len(rows)}"
    return rows


def clean_content(content: str) -> str:
    txt = content.strip()
    if CLOSE_TAG in txt:
        txt = txt.rsplit(CLOSE_TAG, 1)[-1].strip()
    return txt


def score_official(
    dataset: Path, records: List[Dict[str, Any]], use_dataset: bool = True
) -> Dict[str, Any]:
    import evaluation_lib  # type: ignore

    prompt_to_response = {r["prompt"]: r["cleaned_response"] for r in records}
    if use_dataset:
        wanted = {str(r["key"]) for r in records}
        inputs = [i for i in evaluation_lib.read_prompt_list(str(dataset)) if str(i.key) in wanted]
    else:
        inputs = [
            evaluation_lib.InputExample(
                key=int(r["key"]),
                instruction_id_list=list(r["instruction_id_list"]),
                prompt=r["prompt"],
                kwargs=[dict(k) for k in r["kwargs"]],
            )
            for r in records
        ]
    # Strict must run before loose because strict strips None kwargs from shared InputExample objects.
    strict_outputs = [evaluation_lib.test_instruction_following_strict(i, prompt_to_response) for i in inputs]
    loose_outputs = [evaluation_lib.test_instruction_following_loose(i, prompt_to_response) for i in inputs]

    def _metrics(outs: List[Any]) -> Dict[str, Any]:
        np = len(outs)
        pf = sum(1 for o in outs if o.follow_all_instructions)
        ni = sum(len(o.follow_instruction_list) for o in outs)
        nf = sum(sum(1 for f in o.follow_instruction_list if f) for o in outs)
        return {
            "prompt_level": (pf / np) if np else 0.0,
            "instruction_level": (nf / ni) if ni else 0.0,
            "n_prompts": np,
            "n_prompts_following": pf,
            "n_instructions": ni,
            "n_instructions_following": nf,
            "per_key_follow": {str(inp.key): bool(o.follow_all_instructions) for inp, o in zip(inputs, outs)},
        }

    return {"strict": _metrics(strict_outputs), "loose": _metrics(loose_outputs)}


def run_check_only(ifbench_dir: str) -> int:
    _repo, dataset, _nltk = resolve_ifbench_paths(ifbench_dir)
    from ifbench import instructions_registry  # type: ignore

    rows = load_records(dataset)
    missing_ids = sorted(
        {i for r in rows for i in r["instruction_id_list"] if i not in instructions_registry.INSTRUCTION_DICT}
    )
    assert not missing_ids, f"Missing IFBench instruction IDs: {missing_ids}"

    fix_pass = {
        "key": 9991,
        "instruction_id_list": ["count:word_count_range"],
        "prompt": "Write five words.",
        "kwargs": [{"min_words": 4, "max_words": 6}],
        "cleaned_response": clean_content("reasoning</think>One two three four five."),
    }
    fix_fail = {
        "key": 9992,
        "instruction_id_list": ["count:word_count_range"],
        "prompt": "Write five words again.",
        "kwargs": [{"min_words": 4, "max_words": 6}],
        "cleaned_response": clean_content("Too short."),
    }
    res_pass = score_official(dataset, [fix_pass], use_dataset=False)
    res_fail = score_official(dataset, [fix_fail], use_dataset=False)
    assert res_pass["strict"]["prompt_level"] == 1.0, res_pass
    assert res_fail["strict"]["prompt_level"] == 0.0, res_fail
    print(f"[PASS] IFBench --check-only: {len(rows)}/{EXPECTED_COUNT} prompts, SHA256 OK, official verifier fixtures OK")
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
    _repo, dataset, _nltk = resolve_ifbench_paths(args.ifbench_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp_path = out_dir / "responses.jsonl"
    rows = load_records(dataset)
    if args.limit > 0:
        rows = rows[: args.limit]

    base_url = args.url or f"http://127.0.0.1:{args.port}"
    server_identity = fetch_server_identity(base_url)
    manifest = {
        "benchmark": "allenai/IFBench_test",
        "dataset_sha256": EXPECTED_SHA256,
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

    done: Dict[str, dict] = {}
    if args.resume and resp_path.is_file():
        for line in resp_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[str(rec["key"])] = rec

    t_all = time.monotonic()
    with open(resp_path, "a", encoding="utf-8") as outf:
        for idx, r in enumerate(rows):
            key = str(r["key"])
            if key in done:
                continue
            payload = {
                "messages": [{"role": "user", "content": r["prompt"]}],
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
            ch = require_key(resp, "choices", f"ifbench:{key}")[0]
            msg = require_key(ch, "message", f"ifbench:{key}")
            content = msg.get("content")
            if content is None:
                raise KeyError(f"Missing message.content for ifbench:{key}")
            reasoning = msg.get("reasoning_content") or ""
            timings = require_key(resp, "timings", f"ifbench:{key}")
            usage = require_key(resp, "usage", f"ifbench:{key}")
            cleaned = clean_content(content)

            rec = {
                "key": key,
                "prompt": r["prompt"],
                "cleaned_response": cleaned,
                "raw_content": content,
                "reasoning_chars": len(reasoning),
                "finish_reason": require_key(ch, "finish_reason", f"ifbench:{key}"),
                "budget_hit": bool(require_key(timings, "thinking_budget_hit", f"ifbench:{key}")),
                "completion_tokens": int(require_key(usage, "completion_tokens", f"ifbench:{key}")),
                "thinking_tokens": int(require_key(timings, "thinking_tokens", f"ifbench:{key}")),
                "decode_tok_s": float(require_key(timings, "decode_tok_s", f"ifbench:{key}")),
                "spec_tau": float(require_key(timings, "spec_tau", f"ifbench:{key}")),
                "sam_hits": int(require_key(timings, "sam_hits", f"ifbench:{key}")),
                "wall_s": round(wall_s, 3),
            }
            done[key] = rec
            outf.write(json.dumps(rec) + "\n")
            outf.flush()
            if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
                print(
                    f"[IFBench {idx+1:3d}/{len(rows)}] key={key} toks={rec['completion_tokens']} "
                    f"rate={rec['decode_tok_s']:.1f} tok/s tau={rec['spec_tau']:.2f} "
                    f"budget_hit={rec['budget_hit']} ans_chars={len(cleaned)}",
                    flush=True,
                )

    recs = [done[str(r["key"])] for r in rows if str(r["key"]) in done]
    scored = score_official(dataset, recs, use_dataset=True)
    n_p = scored["loose"]["n_prompts"]
    loose_ci = wilson_ci(scored["loose"]["n_prompts_following"], n_p) if n_p else (0.0, 0.0)
    strict_ci = wilson_ci(scored["strict"]["n_prompts_following"], n_p) if n_p else (0.0, 0.0)
    dec_rates = [r["decode_tok_s"] for r in recs if r["decode_tok_s"] > 0]
    taus = [r["spec_tau"] for r in recs if r["spec_tau"] > 0]
    agg = aggregate_throughput(recs)
    summary = {
        "benchmark": "allenai/IFBench_test",
        "dataset_sha256": EXPECTED_SHA256,
        "n_scored": len(recs),
        "expected_total": len(rows),
        "full_dataset_total": EXPECTED_COUNT,
        "metrics": {
            "prompt_level_loose": scored["loose"]["prompt_level"],
            "prompt_level_strict": scored["strict"]["prompt_level"],
            "prompt_loose_wilson_95_ci": [round(loose_ci[0], 4), round(loose_ci[1], 4)],
            "prompt_strict_wilson_95_ci": [round(strict_ci[0], 4), round(strict_ci[1], 4)],
            "instruction_level_loose": scored["loose"]["instruction_level"],
            "instruction_level_strict": scored["strict"]["instruction_level"],
            "n_prompts": scored["loose"]["n_prompts"],
            "n_prompts_loose": scored["loose"]["n_prompts_following"],
            "n_prompts_strict": scored["strict"]["n_prompts_following"],
            "n_instructions": scored["loose"]["n_instructions"],
            "n_instructions_loose": scored["loose"]["n_instructions_following"],
            "n_instructions_strict": scored["strict"]["n_instructions_following"],
        },
        "per_key_loose": scored["loose"]["per_key_follow"],
        "per_key_strict": scored["strict"]["per_key_follow"],
        "thinking_budget_hits": sum(1 for r in recs if r["budget_hit"]),
        "finish_length": sum(1 for r in recs if r["finish_reason"] == "length"),
        "empty_cleaned": sum(1 for r in recs if not r["cleaned_response"]),
        "mean_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in recs), 1) if recs else 0.0,
        "total_completion_tokens": agg["total_completion_tokens"],
        "mean_decode_tok_s": round(statistics.mean(dec_rates), 2) if dec_rates else 0.0,
        "median_decode_tok_s": round(statistics.median(dec_rates), 2) if dec_rates else 0.0,
        "aggregate_decode_tok_s": agg["aggregate_decode_tok_s"],
        "aggregate_wall_tok_s": agg["aggregate_wall_tok_s"],
        "mean_spec_tau": round(statistics.mean(taus), 3) if taus else 0.0,
        "total_sam_hits": sum(r["sam_hits"] for r in recs),
        "wall_s": round(time.monotonic() - t_all, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if not k.startswith("per_key_")}, indent=2), flush=True)
    return 0 if len(recs) == len(rows) else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--ifbench-dir", default="")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--url", default=None)
    ap.add_argument("--out", default="results/ifbench")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--thinking-budget", type=int, default=None)
    args = ap.parse_args()
    if args.check_only:
        return run_check_only(args.ifbench_dir)
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

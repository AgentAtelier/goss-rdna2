#!/usr/bin/env python3
"""Fixed-prompt greedy HTTP throughput & SHA-256 parity bench for goss-server."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_stats import require_key  # noqa: E402
from telemetry import summarize_csv  # noqa: E402


def post_chat(base_url: str, payload: dict, timeout_s: float) -> dict:
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def prompt_payload(text: str, max_tokens: int) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "Continue the user's text exactly where it stops."},
            {"role": "user", "content": text},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }


def parse_response_record(
    arm: str, mode: str, rnd: int, label: str, resp: dict, wall_s: float
) -> Dict[str, Any]:
    choices = require_key(resp, "choices", f"{arm}/{label}")
    choice = choices[0]
    msg = require_key(choice, "message", f"{arm}/{label}")
    content = msg.get("content")
    if content is None:
        raise KeyError(f"Missing message.content for {arm}/{label}")
    reasoning = msg.get("reasoning_content") or ""
    full_text = (reasoning + "</think>" + content) if reasoning else content

    timings = require_key(resp, "timings", f"{arm}/{label}")
    usage = require_key(resp, "usage", f"{arm}/{label}")

    dec = float(require_key(timings, "decode_tok_s", f"{arm}/{label}/timings"))
    tau = float(require_key(timings, "spec_tau", f"{arm}/{label}/timings"))
    pre = float(require_key(timings, "prompt_per_second", f"{arm}/{label}/timings"))
    ptok = int(require_key(usage, "prompt_tokens", f"{arm}/{label}/usage"))
    ctok = int(require_key(usage, "completion_tokens", f"{arm}/{label}/usage"))

    return {
        "arm": arm,
        "mode": mode,
        "round": rnd,
        "prompt": label,
        "finish_reason": require_key(choice, "finish_reason", f"{arm}/{label}"),
        "prompt_tokens": ptok,
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "completion_tokens": ctok,
        "prefill_tok_s": round(pre, 2),
        "decode_tok_s": round(dec, 2),
        "spec_tau": round(tau, 3),
        "thinking_tokens": int(require_key(timings, "thinking_tokens", f"{arm}/{label}/timings")),
        "wall_s": round(wall_s, 3),
        "answer_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        "answer_chars": len(full_text),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--mode", choices=["decode", "prefill"], default="decode")
    ap.add_argument("--prompt-file", action="append", required=True, help="LABEL:PATH")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--telemetry-csv", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    max_tokens = args.gen if args.mode == "decode" else 1
    prompts: List[Tuple[str, str]] = []
    for spec in args.prompt_file:
        label, _, path = spec.partition(":")
        if not path:
            sys.exit(f"--prompt-file expects LABEL:PATH, got {spec!r}")
        prompts.append((label, Path(path).read_text(encoding="utf-8")))

    args.out.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"
    recs: List[dict] = []

    t0 = time.monotonic()
    post_chat(base_url, prompt_payload("Hello.", 2), args.timeout)
    print(f"[{args.arm}] warmup {time.monotonic() - t0:.2f}s", flush=True)

    with (args.out / "bench.jsonl").open("w", encoding="utf-8") as fh:
        for rnd in range(args.rounds):
            for label, text in prompts:
                t1 = time.monotonic()
                resp = post_chat(base_url, prompt_payload(text, max_tokens), args.timeout)
                wall_s = time.monotonic() - t1
                rec = parse_response_record(args.arm, args.mode, rnd, label, resp, wall_s)
                recs.append(rec)
                fh.write(json.dumps(rec) + "\n")
                print(
                    f"[{args.arm}] {label} r{rnd} pt={rec['prompt_tokens']} ct={rec['completion_tokens']} "
                    f"pf={rec['prefill_tok_s']:.1f} dec={rec['decode_tok_s']:.2f} tau={rec['spec_tau']:.3f} "
                    f"sha={rec['answer_sha256']}",
                    flush=True,
                )

    power_med: Optional[float] = None
    tel_summary: Optional[Dict[str, Any]] = None
    if args.telemetry_csv and Path(args.telemetry_csv).is_file():
        tel_summary = summarize_csv(Path(args.telemetry_csv))
        power_med = tel_summary.get("power_med_w")

    summary: Dict[str, Any] = {
        "arm": args.arm,
        "mode": args.mode,
        "rounds": args.rounds,
        "telemetry": tel_summary,
        "prompts": {},
    }
    for label, _ in prompts:
        sel = [r for r in recs if r["prompt"] == label]
        decs = [r["decode_tok_s"] for r in sel if r["decode_tok_s"] > 0]
        pres = [r["prefill_tok_s"] for r in sel if r["prefill_tok_s"] > 0]
        taus = [r["spec_tau"] for r in sel if r["spec_tau"] > 0]
        shas = {r["answer_sha256"] for r in sel}
        med_dec = statistics.median(decs) if decs else 0.0
        summary["prompts"][label] = {
            "n": len(sel),
            "prompt_tokens": int(round(statistics.mean([r["prompt_tokens"] for r in sel]))),
            "mean_prefill_tok_s": round(statistics.mean(pres), 2) if pres else 0.0,
            "median_prefill_tok_s": round(statistics.median(pres), 2) if pres else 0.0,
            "mean_decode_tok_s": round(statistics.mean(decs), 2) if decs else 0.0,
            "median_decode_tok_s": round(med_dec, 2),
            "decode_tok_per_w": round(med_dec / power_med, 3) if (power_med and med_dec > 0) else None,
            "mean_spec_tau": round(statistics.mean(taus), 3) if taus else 0.0,
            "mean_completion_tokens": round(statistics.mean([r["completion_tokens"] for r in sel]), 1),
            "answer_sha256": sorted(shas),
            "rounds_agree": len(shas) == 1,
        }
        print(f"PARITY {label} {' '.join(sorted(shas))}", flush=True)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

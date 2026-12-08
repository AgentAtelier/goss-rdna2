#!/usr/bin/env python3
"""Self-contained HellaSwag case builder, bin/goss-bench-eval runner, and paired scorer."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_stats import mcnemar_exact, require_key, wilson_ci  # noqa: E402

CASE_RE = re.compile(r"^CASE\s+(t\d+e\d)\s+nll_sum=([-+0-9.eE]+)\s+n_tok=(\d+)\s+nll_mean=([-+0-9.eE]+)\s*$")


def build_cases(args: argparse.Namespace) -> int:
    bench_bin = Path(args.bench_bin or (REPO_ROOT / "bin" / "goss-bench-eval"))
    cmd = [
        str(bench_bin),
        "--build-hellaswag",
        "--txt", args.txt,
        "--model", args.model,
        "--tokenizer", args.tokenizer,
        "--out-cases", args.out_cases,
        "--out-meta", args.out_meta,
        "--start", str(args.start),
        "--tasks", str(args.tasks),
    ]
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", HSA_OVERRIDE_GFX_VERSION="")
    subprocess.run(cmd, check=True, env=env)
    return 0


def score_run(args: argparse.Namespace) -> int:
    bench_bin = Path(args.bench_bin or (REPO_ROOT / "bin" / "goss-bench-eval"))
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    labels: Dict[str, int] = require_key(meta, "labels", args.meta)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = out_dir / f"{args.arm}_stdout.log"

    cmd = [
        str(bench_bin),
        "--model", args.model,
        "--cases", args.cases,
        "--trunk", args.trunk,
        "--prefill-a4", args.prefill_a4,
        "--prefill-pv", args.prefill_pv,
        "--prefill-flush", args.prefill_flush,
        "--ctx", str(args.ctx),
        "--pool", str(args.pool),
        "--active", str(args.active),
        "--sparse-prefill", str(args.sparse_prefill),
        "--ub", str(args.ub),
    ]
    if args.no_sha256:
        cmd.append("--no-sha256")
    if args.self_check:
        cmd.append("--self-check")
    if args.mallard:
        cmd.extend(["--mallard", args.mallard])
    if args.mallard_idx_int8 is not None:
        cmd.append("--mallard-idx-int8" if args.mallard_idx_int8 else "--no-mallard-idx-int8")
    if args.mallard_block_topk:
        cmd.extend(["--mallard-block-topk", str(args.mallard_block_topk)])
    if args.w8_gqa:
        cmd.extend(["--w8-gqa", args.w8_gqa, "--w8-gqa-mode", args.w8_gqa_mode])

    proc = subprocess.run(cmd, text=True, capture_output=True)
    stdout_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode

    scores: Dict[str, Dict[int, float]] = {}
    for line in (proc.stdout or "").splitlines():
        m = CASE_RE.match(line.strip())
        if not m:
            continue
        cname, _nsum, _ntok, nmean = m.group(1), float(m.group(2)), int(m.group(3)), float(m.group(4))
        tkey, e_idx = cname[:-2], int(cname[-1])
        scores.setdefault(tkey, {})[e_idx] = nmean

    outcomes: Dict[str, bool] = {}
    correct = 0
    for tkey in sorted(labels.keys()):
        if tkey not in scores or len(scores[tkey]) != 4:
            raise RuntimeError(f"Incomplete endings for HellaSwag task {tkey}")
        gold = int(labels[tkey])
        best_e = min(range(4), key=lambda e: scores[tkey][e])
        ok = best_e == gold
        outcomes[tkey] = ok
        if ok:
            correct += 1

    total = len(labels)
    lo, hi = wilson_ci(correct, total)
    res = {
        "arm": args.arm,
        "model": args.model,
        "trunk": args.trunk,
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "accuracy_pct": round(100.0 * correct / total, 2),
        "wilson_95_ci_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "outcomes": outcomes,
    }
    out_json = out_dir / f"{args.arm}_results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[hellaswag {args.arm}] {correct}/{total} = {res['accuracy_pct']:.2f}% "
        f"[95% CI {res['wilson_95_ci_pct'][0]:.2f}, {res['wilson_95_ci_pct'][1]:.2f}] -> {out_json}",
        flush=True,
    )
    return 0


def compare_arms(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.arm_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.arm_b).read_text(encoding="utf-8"))
    oa: Dict[str, bool] = require_key(a, "outcomes", args.arm_a)
    ob: Dict[str, bool] = require_key(b, "outcomes", args.arm_b)
    keys = sorted(set(oa.keys()) & set(ob.keys()))
    if len(keys) != len(oa) or len(keys) != len(ob) or not keys:
        raise RuntimeError("Paired arms do not share identical task keys")
    n11 = sum(1 for k in keys if oa[k] and ob[k])
    n10 = sum(1 for k in keys if oa[k] and not ob[k])
    n01 = sum(1 for k in keys if not oa[k] and ob[k])
    n00 = sum(1 for k in keys if not oa[k] and not ob[k])
    pval = mcnemar_exact(n10, n01)
    diff_pp = (sum(ob.values()) - sum(oa.values())) * 100.0 / len(keys)
    out = {
        "arm_a": a["arm"],
        "arm_b": b["arm"],
        "n": len(keys),
        "acc_a_pct": a["accuracy_pct"],
        "acc_b_pct": b["accuracy_pct"],
        "delta_b_minus_a_pp": round(diff_pp, 2),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "mcnemar_exact_p": pval,
    }
    print(json.dumps(out, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--bench-bin", default="")
    p_b.add_argument("--txt", required=True)
    p_b.add_argument("--model", required=True)
    p_b.add_argument("--tokenizer", required=True)
    p_b.add_argument("--out-cases", required=True)
    p_b.add_argument("--out-meta", required=True)
    p_b.add_argument("--start", type=int, default=0)
    p_b.add_argument("--tasks", type=int, default=500)

    p_s = sub.add_parser("score")
    p_s.add_argument("--bench-bin", default="")
    p_s.add_argument("--arm", required=True)
    p_s.add_argument("--model", required=True)
    p_s.add_argument("--cases", required=True)
    p_s.add_argument("--meta", required=True)
    p_s.add_argument("--out-dir", required=True)
    p_s.add_argument("--trunk", default="auto")
    p_s.add_argument("--mallard", default="")
    p_s.add_argument("--mallard-idx-int8", type=int, default=None)
    p_s.add_argument("--mallard-block-topk", type=int, default=0)
    p_s.add_argument("--w8-gqa", default="")
    p_s.add_argument("--w8-gqa-mode", default="kvo")
    p_s.add_argument("--prefill-a4", default="all")
    p_s.add_argument("--prefill-pv", default="auto")
    p_s.add_argument("--prefill-flush", default="lazy")
    p_s.add_argument("--ctx", type=int, default=16384)
    p_s.add_argument("--pool", default="8192")
    p_s.add_argument("--active", type=int, default=16384)
    p_s.add_argument("--sparse-prefill", type=int, default=0)
    p_s.add_argument("--ub", type=int, default=512)
    p_s.add_argument("--self-check", action="store_true")
    p_s.add_argument("--no-sha256", action="store_true")

    p_c = sub.add_parser("compare")
    p_c.add_argument("arm_a")
    p_c.add_argument("arm_b")
    p_c.add_argument("--out-json", default="")

    args = ap.parse_args()
    if args.cmd == "build":
        return build_cases(args)
    if args.cmd == "score":
        return score_run(args)
    return compare_arms(args)


if __name__ == "__main__":
    raise SystemExit(main())

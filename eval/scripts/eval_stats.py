#!/usr/bin/env python3
"""Statistical helpers, strict parsers, and dataset quarantine guards for Goss evals."""

from __future__ import annotations

import json
import math
import random
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from audit_datasets import QUARANTINED_RULERS, is_quarantined_ruler  # noqa: E402


def require_key(mapping: Mapping[str, Any], key: str, context: str = "") -> Any:
    """Strictly extract a required key; never silently default missing metrics."""
    if key not in mapping or mapping[key] is None:
        where = f" in {context}" if context else ""
        raise KeyError(f"Missing required key {key!r}{where}")
    return mapping[key]


def assert_not_quarantined(name: str, context: str = "") -> None:
    """Fail hard if a caller references a retired/quarantined KLD/PPL ruler."""
    if is_quarantined_ruler(name):
        where = f" ({context})" if context else ""
        raise ValueError(f"Quarantined ruler rejected{where}: {name!r}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of range [0, {n}]")
    p = k / n
    z2n = (z * z) / n
    denom = 1.0 + z2n
    center = (p + 0.5 * z2n) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(n10: int, n01: int) -> float:
    """Two-sided exact binomial McNemar p-value from discordant pair counts."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative: n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 1.0
    m = min(n10, n01)
    # Sum binomial PMFs for 0..m with p=0.5, then double (clipped at 1.0).
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap mean difference (b - a) and 95% percentile CI."""
    if len(a_vals) != len(b_vals) or not a_vals:
        raise ValueError("Paired bootstrap inputs must be non-empty and equal length")
    diffs = [float(b) - float(a) for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return (mean_diff, boots[lo_idx], boots[hi_idx])


_IDENTITY_KEYS = (
    "model",
    "model_header_sha256",
    "model_payload_sha256",
    "model_file_bytes",
    "trunk",
    "ctx",
    "pool_tokens",
    "active_tokens",
    "ub",
    "mallard",
    "mallard_idx_int8",
    "mallard_block_topk",
    "w8_gqa",
    "prefill_a4",
    "prefill_pv",
    "prefill_flush",
    "spec_mode",
    "max_draft",
    "mtp",
    "dmtp",
    "mtp_steps",
    "sam",
    "adaptive_draft",
    "reasoning_format",
    "default_reasoning_effort",
    "default_thinking_budget",
    "default_max_tokens",
)


def fetch_server_identity(base_url: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Query {base_url}/health and extract stable configuration identity fields."""
    url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
    extracted = {k: data[k] for k in _IDENTITY_KEYS if k in data}
    if not extracted:
        extracted = {k: data[k] for k in sorted(data.keys()) if k not in ("status", "ok")}
    return extracted


def verify_or_write_run_manifest(
    out_dir: Path,
    manifest: Mapping[str, Any],
    resume: bool,
    responses_filename: str = "responses.jsonl",
) -> Path:
    """Enforce configuration identity across --resume runs via out_dir/run_manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"
    resp_path = out_dir / responses_filename
    has_responses = resp_path.is_file() and resp_path.stat().st_size > 0

    if not resume:
        if has_responses:
            raise ValueError(
                f"Cannot start a non-resumed run in {out_dir}: {responses_filename} already exists "
                "(pass --resume to extend it or choose a fresh --out directory)."
            )
        manifest_path.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest_path

    if has_responses:
        if not manifest_path.is_file():
            raise ValueError(
                f"Cannot --resume in {out_dir}: missing {manifest_path.name} "
                "(cannot verify prior model/preset/sampling identity)."
            )
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        limit_expanded = False
        for k, expected_val in manifest.items():
            if k not in stored:
                mismatches.append(f"{k}: missing in stored manifest (current={expected_val!r})")
                continue
            if k == "limit":
                prev_lim = int(stored[k])
                cur_lim = int(expected_val)
                # limit=0 means full benchmark; allow extending (e.g. 30 -> 100 or 30 -> 0), reject shrinking.
                valid_ext = (prev_lim == cur_lim) or (cur_lim == 0 and prev_lim > 0) or (prev_lim > 0 and cur_lim > prev_lim)
                if not valid_ext:
                    mismatches.append(f"limit: stored={prev_lim!r} cannot be shrunk to current={cur_lim!r}")
                elif prev_lim != cur_lim:
                    limit_expanded = True
                continue
            if stored[k] != expected_val:
                mismatches.append(f"{k}: stored={stored[k]!r} != current={expected_val!r}")
        if mismatches:
            raise ValueError(
                "Cannot --resume: configuration mismatch in run_manifest.json: "
                + "; ".join(mismatches)
            )
        if limit_expanded:
            manifest_path.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest_path

    manifest_path.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def aggregate_throughput(recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute total tokens and token-weighted aggregate decode and wall-clock tok/s."""
    total_tokens = sum(int(r.get("completion_tokens", 0) or 0) for r in recs)
    total_wall_s = sum(float(r.get("wall_s", 0.0) or 0.0) for r in recs)
    total_decode_s = 0.0
    decode_tokens = 0
    for r in recs:
        toks = int(r.get("completion_tokens", 0) or 0)
        rate = float(r.get("decode_tok_s", 0.0) or 0.0)
        if toks > 0 and rate > 0.0:
            total_decode_s += toks / rate
            decode_tokens += toks
    return {
        "total_completion_tokens": total_tokens,
        "aggregate_decode_tok_s": round(decode_tokens / total_decode_s, 2) if total_decode_s > 0.0 else 0.0,
        "aggregate_wall_tok_s": round(total_tokens / total_wall_s, 2) if total_wall_s > 0.0 else 0.0,
    }


__all__ = [
    "QUARANTINED_RULERS",
    "aggregate_throughput",
    "assert_not_quarantined",
    "fetch_server_identity",
    "is_quarantined_ruler",
    "mcnemar_exact",
    "paired_bootstrap_ci",
    "require_key",
    "verify_or_write_run_manifest",
    "wilson_ci",
]

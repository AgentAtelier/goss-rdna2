#!/usr/bin/env python3
"""Statistical helpers, strict parsers, and dataset quarantine guards for Goss evals."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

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


__all__ = [
    "QUARANTINED_RULERS",
    "assert_not_quarantined",
    "is_quarantined_ruler",
    "mcnemar_exact",
    "paired_bootstrap_ci",
    "require_key",
    "wilson_ci",
]

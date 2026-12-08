#!/usr/bin/env python3
"""Dataset & corpus provenance audit + retired-ruler quarantine gate.

CPU-only (stdlib + numpy). Verifies zero 16-gram overlap between active
calibration sets and active KLD/PPL evaluation corpora, enforces retired-ruler
quarantine metadata, and writes `docs/DATASET_MANIFEST.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


QUARANTINED_RULERS: Dict[str, str] = {
    "needle_128k_kld": "Needle-in-haystack 128K fails precision-monotonicity for KLD/PPL; retrieval accuracy only.",
    "json_real_2k": "Fails teacher-lowest and precision-monotonicity KLD/PPL gate.",
    "json_tool_2k": "Retired synthetic JSON KLD domain (non-monotonic precision ranking).",
    "math_cot_2k": "Retired synthetic CoT KLD domain (replaced by math_real_2k).",
    "calib_v06_64x512": "512-token sequences corrupt Gated DeltaNet ssm_beta_alpha + ssm_out Hessians (require seq_len >= 2048).",
    "code24": "Unreproducible legacy 24-task code holdout (use HumanEval / IFBench).",
    "corpus_64k_v1": "Superseded by corpus_ext_131k_ids.csv (zero calibration/eval overlap verified).",
    "cross_rung_dense_ppl": "Cross-rung single-window dense PPL is non-comparable across prefix lengths; use matched-tail scoring.",
}


def is_quarantined_ruler(name: str) -> bool:
    """Return True if a ruler/dataset identifier is quarantined from active KLD/PPL or calibration use."""
    key = name.strip().lower()
    if key in QUARANTINED_RULERS:
        return True
    if key in ("needle_128k_kld_ppl", "json_real_2k.bin", "json_tool_2k.bin", "math_cot_2k.bin", "calib_tokens_v06_64x512.bin", "corpus_ids_65536.csv"):
        return True
    return False


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    role: str        # calibration | eval_kld | eval_task | eval_retrieval | retired
    status: str      # active | retrieval_only | quarantined
    fmt: str         # bin_i32 | csv_ids | text | jsonl | dir
    rel_path: str
    seq_len: Optional[int] = None
    notes: str = ""
    quarantine_reason: str = ""
    research_rel_path: str = ""
    research_notes: str = ""


DATASET_SPECS: List[DatasetSpec] = [
    # Active calibration
    DatasetSpec(
        dataset_id="calib_md_32x2048",
        role="calibration",
        status="active",
        fmt="bin_i32",
        rel_path="goss/results/quality_sprint_20261128/calib_md_32x2048.bin",
        seq_len=2048,
        notes="32x2048 multi-domain calibration (30 train + 2 held-out guard seqs) for NL4 GPTQ",
        research_rel_path="data/corpora/calib_md_32x2048.bin",
    ),
    DatasetSpec(
        dataset_id="calib_tokens_32x2048",
        role="calibration",
        status="active",
        fmt="bin_i32",
        rel_path="goss/fassong/gptq_v05/calib_tokens_32x2048.bin",
        seq_len=2048,
        notes="32x2048 v0.5 W4 GPTQ calibration tokens",
    ),
    # Active KLD / PPL eval corpora
    DatasetSpec(
        dataset_id="corpus_ext_131k",
        role="eval_kld",
        status="active",
        fmt="csv_ids",
        rel_path="goss2/data/corpus_ext_131k_ids.csv",
        notes="131,072-token external alternating Code/Prose corpus (--match-tail 128000 --score-len 512)",
        research_rel_path="data/corpora/corpus_ext_131k_ids.csv",
    ),
    DatasetSpec(
        dataset_id="code_2k",
        role="eval_kld",
        status="active",
        fmt="bin_i32",
        rel_path="goss/mooss/quality_gate_a/code_2k.bin",
        seq_len=2048,
        notes="2,048-token code KLD/PPL domain (score last 1,024 tokens)",
    ),
    DatasetSpec(
        dataset_id="prose_2k",
        role="eval_kld",
        status="active",
        fmt="bin_i32",
        rel_path="goss/mooss/quality_gate_a/prose_2k.bin",
        seq_len=2048,
        notes="2,048-token prose KLD/PPL domain (score last 1,024 tokens)",
        research_rel_path="data/corpora/prose_2k.bin",
    ),
    DatasetSpec(
        dataset_id="math_real_2k",
        role="eval_kld",
        status="active",
        fmt="bin_i32",
        rel_path="goss/mooss/step1_attribution/math_real_2k.bin",
        seq_len=2048,
        notes="2,048-token math KLD/PPL domain (score last 1,024 tokens)",
        research_rel_path="data/corpora/math_real_2k.bin",
    ),
    # Active task / prompt benchmarks
    DatasetSpec(
        dataset_id="hellaswag_val_full",
        role="eval_task",
        status="active",
        fmt="text",
        rel_path="goss2/data/hellaswag_val_full.txt",
        notes="Full HellaSwag validation split (10,042 items)",
    ),
    DatasetSpec(
        dataset_id="if_holdout",
        role="eval_task",
        status="active",
        fmt="jsonl",
        rel_path="goss/mooss/v11_holdout/if_holdout.jsonl",
        notes="Instruction-following holdout prompts",
        research_rel_path="data/corpora/if_holdout.jsonl",
    ),
    # Retrieval-only needle benchmarks (NEVER KLD/PPL)
    DatasetSpec(
        dataset_id="needle_27k",
        role="eval_retrieval",
        status="retrieval_only",
        fmt="csv_ids",
        rel_path="goss/mooss/quality_gate_a/needle_27k_ids.csv",
        notes="27K needle retrieval accuracy only (never rank KLD/PPL)",
        research_rel_path="data/corpora/needle_27k_clean_ids.csv",
        research_notes="Sanitized public replacement (needle_27k_clean_ids.csv) for original workspace-scraped needle_27k",
    ),
    DatasetSpec(
        dataset_id="needle_64k",
        role="eval_retrieval",
        status="retrieval_only",
        fmt="csv_ids",
        rel_path="goss/results/ps3_probes_20261129/needle_64k_ids.csv",
        notes="64K needle retrieval accuracy only (never rank KLD/PPL)",
        research_rel_path="data/corpora/needle_64k_clean_ids.csv",
        research_notes="Sanitized public replacement (needle_64k_clean_ids.csv) for original workspace-scraped needle_64k",
    ),
    DatasetSpec(
        dataset_id="needle_128k",
        role="eval_retrieval",
        status="retrieval_only",
        fmt="csv_ids",
        rel_path="goss/results/path_b1_20261129/needle_128k_ids.csv",
        notes="128K needle retrieval accuracy only; KLD/PPL usage quarantined",
        quarantine_reason=QUARANTINED_RULERS["needle_128k_kld"],
        research_rel_path="data/corpora/needle_128k_clean_ids.csv",
        research_notes="Sanitized public replacement (needle_128k_clean_ids.csv) for original workspace-scraped needle_128k",
    ),
    # Quarantined / retired rulers
    DatasetSpec(
        dataset_id="json_real_2k",
        role="retired",
        status="quarantined",
        fmt="bin_i32",
        rel_path="goss/mooss/step1_attribution/json_real_2k.bin",
        seq_len=2048,
        quarantine_reason=QUARANTINED_RULERS["json_real_2k"],
    ),
    DatasetSpec(
        dataset_id="json_tool_2k",
        role="retired",
        status="quarantined",
        fmt="bin_i32",
        rel_path="goss/mooss/quality_gate_a/json_tool_2k.bin",
        seq_len=2048,
        quarantine_reason=QUARANTINED_RULERS["json_tool_2k"],
    ),
    DatasetSpec(
        dataset_id="math_cot_2k",
        role="retired",
        status="quarantined",
        fmt="bin_i32",
        rel_path="goss/mooss/quality_gate_a/math_cot_2k.bin",
        seq_len=2048,
        quarantine_reason=QUARANTINED_RULERS["math_cot_2k"],
    ),
    DatasetSpec(
        dataset_id="calib_v06_64x512",
        role="retired",
        status="quarantined",
        fmt="bin_i32",
        rel_path="goss/mooss/step2_autoround_probe/calib_tokens_v06_64x512.bin",
        seq_len=512,
        quarantine_reason=QUARANTINED_RULERS["calib_v06_64x512"],
    ),
    DatasetSpec(
        dataset_id="corpus_64k_v1",
        role="retired",
        status="quarantined",
        fmt="csv_ids",
        rel_path="goss/mooss/v1_prep/g2_data/corpus_ids_65536.csv",
        quarantine_reason=QUARANTINED_RULERS["corpus_64k_v1"],
    ),
    DatasetSpec(
        dataset_id="code24_holdout",
        role="retired",
        status="quarantined",
        fmt="dir",
        rel_path="goss/mooss/v11_holdout/code_holdout",
        quarantine_reason=QUARANTINED_RULERS["code24"],
    ),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_token_sequences(path: Path, fmt: str, seq_len: Optional[int] = None) -> List[np.ndarray]:
    """Load token IDs from `bin_i32` or `csv_ids` into a list of 1-D int32 arrays."""
    if fmt == "bin_i32":
        arr = np.fromfile(path, dtype="<i4")
        if seq_len is not None and seq_len > 0 and arr.size % seq_len == 0:
            return [arr[i : i + seq_len] for i in range(0, arr.size, seq_len)]
        return [arr]
    if fmt == "csv_ids":
        txt = path.read_text(encoding="utf-8").strip()
        if not txt:
            return []
        vals = [int(x) for x in txt.replace("\n", ",").split(",") if x.strip()]
        return [np.asarray(vals, dtype="<i4")]
    raise ValueError(f"Unsupported token sequence format: {fmt}")


def extract_16grams(sequences: Sequence[np.ndarray], k: int = 16) -> Set[bytes]:
    """Extract all contiguous k-grams of int32 token IDs as exact 64-byte keys."""
    grams: Set[bytes] = set()
    for seq in sequences:
        arr = np.ascontiguousarray(seq, dtype="<i4")
        if arr.size < k:
            continue
        view = np.lib.stride_tricks.sliding_window_view(arr, k)
        for row in view:
            grams.add(row.tobytes())
    return grams


def compute_16gram_overlap(a_seqs: Sequence[np.ndarray], b_seqs: Sequence[np.ndarray], k: int = 16) -> int:
    """Return number of shared k-grams between two token sequence collections."""
    ga = extract_16grams(a_seqs, k=k)
    gb = extract_16grams(b_seqs, k=k)
    return len(ga & gb)


def run_audit(
    experiments_root: Optional[Path] = None,
    out_path: Optional[Path] = None,
    research_root: Optional[Path] = None,
    strict_all: Optional[bool] = None,
) -> dict:
    if experiments_root is None and research_root is None:
        raise ValueError("Provide at least one of experiments_root or research_root")
    exp_root = experiments_root.resolve() if experiments_root is not None else None
    res_root = research_root.resolve() if research_root is not None else None
    if strict_all is None:
        strict_all = exp_root is not None

    entries: List[dict] = []
    loaded_seqs: Dict[str, List[np.ndarray]] = {}

    for spec in DATASET_SPECS:
        local_p = (exp_root / spec.rel_path) if exp_root is not None else None
        res_p = (res_root / spec.research_rel_path) if (res_root is not None and spec.research_rel_path) else None

        resolved_p: Optional[Path] = None
        availability = "unavailable"
        if local_p is not None and local_p.exists():
            resolved_p = local_p
            availability = "verified_local"
        elif res_p is not None and res_p.exists():
            resolved_p = res_p
            availability = "verified_research"

        exists = resolved_p is not None
        entry: dict = {
            "id": spec.dataset_id,
            "role": spec.role,
            "status": spec.status,
            "format": spec.fmt,
            "provenance": spec.rel_path,
            "present": exists,
            "availability": availability,
        }
        if spec.research_rel_path:
            entry["research_path"] = spec.research_rel_path
        if spec.notes:
            entry["notes"] = spec.notes
        if availability == "verified_research" and spec.research_notes:
            entry["research_notes"] = spec.research_notes
        if spec.quarantine_reason:
            entry["quarantine_reason"] = spec.quarantine_reason

        if exists and resolved_p is not None and resolved_p.is_file():
            entry["bytes"] = int(resolved_p.stat().st_size)
            entry["sha256"] = _sha256_file(resolved_p)
            if spec.fmt in ("bin_i32", "csv_ids"):
                seqs = load_token_sequences(resolved_p, spec.fmt, seq_len=spec.seq_len)
                loaded_seqs[spec.dataset_id] = seqs
                entry["n_tokens"] = int(sum(s.size for s in seqs))
                entry["n_sequences"] = len(seqs)
            elif spec.fmt == "jsonl":
                entry["n_lines"] = sum(1 for _ in resolved_p.open("r", encoding="utf-8"))
        elif exists and resolved_p is not None and resolved_p.is_dir():
            files = sorted(f for f in resolved_p.rglob("*") if f.is_file())
            entry["n_files"] = len(files)
            entry["bytes"] = int(sum(f.stat().st_size for f in files))
        else:
            entry["bytes"] = None
            entry["sha256"] = None

        entries.append(entry)

    # Active calibration vs active KLD/PPL eval 16-gram overlap gate
    cal_ids = [s.dataset_id for s in DATASET_SPECS if s.role == "calibration" and s.status == "active"]
    eval_ids = [s.dataset_id for s in DATASET_SPECS if s.role == "eval_kld" and s.status == "active"]

    overlap_matrix: Dict[str, Dict[str, int]] = {}
    nonzero_overlaps: List[str] = []
    skipped_pairs: List[str] = []
    verified_pairs = 0
    for cid in cal_ids:
        if cid not in loaded_seqs:
            if strict_all:
                raise FileNotFoundError(f"Missing active calibration set: {cid}")
            for eid in eval_ids:
                skipped_pairs.append(f"{cid} x {eid}")
            continue
        c_grams = extract_16grams(loaded_seqs[cid])
        overlap_matrix[cid] = {}
        for eid in eval_ids:
            if eid not in loaded_seqs:
                if strict_all:
                    raise FileNotFoundError(f"Missing active eval corpus: {eid}")
                skipped_pairs.append(f"{cid} x {eid}")
                continue
            e_grams = extract_16grams(loaded_seqs[eid])
            ov = len(c_grams & e_grams)
            overlap_matrix[cid][eid] = ov
            verified_pairs += 1
            if ov > 0:
                nonzero_overlaps.append(f"{cid} x {eid} = {ov}")

    if verified_pairs == 0:
        raise FileNotFoundError("No active calibration/eval dataset pairs were available to verify 16-gram overlap")

    if nonzero_overlaps:
        raise AssertionError(
            "Non-zero 16-gram overlap detected between active calibration and eval sets: "
            + ", ".join(nonzero_overlaps)
        )

    manifest = {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_overlap_verified": True,
        "verified_pairs": verified_pairs,
        "skipped_unavailable_pairs": skipped_pairs,
        "calibration_vs_eval_16gram_overlap": overlap_matrix,
        "quarantined_rulers": QUARANTINED_RULERS,
        "datasets": entries,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Audit calibration/eval datasets and enforce retired-ruler quarantine.")
    ap.add_argument("--experiments-root", type=Path, default=None, help="Optional historical experiments/ workspace root")
    ap.add_argument("--research-root", type=Path, default=None, help="Optional goss-research checkout root")
    ap.add_argument("--strict-all", action="store_true", help="Fail if any active calibration or eval corpus is unavailable")
    ap.add_argument("--out", type=Path, default=Path("docs/DATASET_MANIFEST.json"), help="Output manifest JSON path")
    args = ap.parse_args(argv)

    if args.experiments_root is None and args.research_root is None:
        ap.error("Pass at least one of --experiments-root or --research-root")

    strict_all = True if args.strict_all else (args.experiments_root is not None)
    manifest = run_audit(
        experiments_root=args.experiments_root,
        out_path=args.out,
        research_root=args.research_root,
        strict_all=strict_all,
    )
    n_ds = len(manifest["datasets"])
    n_avail = sum(1 for d in manifest["datasets"] if d["present"])
    n_q = sum(1 for d in manifest["datasets"] if d["status"] == "quarantined")
    print(
        f"[audit_datasets] Checked {n_ds} datasets ({n_avail} available, {n_q} quarantined), "
        f"{manifest['verified_pairs']} calibration/eval pairs verified with 0 16-gram overlaps -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

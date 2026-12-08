#!/usr/bin/env python3
"""Compare two rocprofv3 kernel traces by kernel symbol, in the decode phase only.

Why: the CTX-TAX single-token step costs ~43 ms (N=1). A wall-clock difference between two
`--active` settings says nothing about which kernel pays it. rocprofv3 kernel dispatch traces
carry one row per dispatch with Start_Timestamp and Duration, so summing Duration per
Kernel_Name gives the device-side time split -- and the difference between two otherwise
identical runs attributes the delta to a symbol.

Phase split: a ctxtax leg prefills its populated length once and then runs
`warmup + steps` decode dispatches.  Prefill and decode are separated by the largest gap
between consecutive dispatch start times in the trace (prefill end -> host-side fork/reset).
Everything after that gap is the decode phase.  Both traces must be split the same way; the
script prints the gap size and the row count on each side so a bad split is visible.

Usage:
  diff_kernel_trace.py A.csv B.csv [--label-a X] [--label-b Y] [--top 30] [--min-ms 0.05]
  diff_kernel_trace.py A.csv B.csv --all      # whole trace, no phase split (control)

Each side may be a single .csv or a directory (all *.csv in it are concatenated).
Durations in the rocprofv3 CSV are nanoseconds; output is milliseconds.
Rows with an empty Kernel_Name (memory copies, barriers) are excluded and counted.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict


def norm_key(row, *candidates):
    """Find a column key case/punctuation-insensitively."""
    flat = {k.replace("_", "").replace(" ", "").lower(): k for k in row}
    for cand in candidates:
        k = flat.get(cand.replace("_", "").replace(" ", "").lower())
        if k is not None:
            return k
    return None


def load(paths):
    rows = []
    skipped_empty = 0
    skipped_no_dur = 0
    skipped_files = []
    for path in paths:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                skipped_files.append(path)
                continue
            first = reader.fieldnames
            kn = norm_key({k: None for k in first}, "Kernel_Name", "KernelName", "Name")
            st = norm_key({k: None for k in first}, "Start_Timestamp", "StartTimestamp", "Start")
            du = norm_key({k: None for k in first}, "Duration", "DurationNs", "Duration_Ns")
            en = norm_key({k: None for k in first}, "End_Timestamp", "EndTimestamp", "End")
            # rocprofv3 writes sidecar CSVs (trace_agent_info.csv) next to the trace; a
            # directory input must skip those, not fail on them. Its kernel trace carries
            # Start_Timestamp + End_Timestamp and no Duration column, so derive it.
            if not (kn and st and (du or en)):
                skipped_files.append(path)
                continue
            for r in reader:
                name = (r.get(kn) or "").strip()
                if not name:
                    skipped_empty += 1
                    continue
                try:
                    start = int(r[st])
                    dur = int(r[du]) if du else int(r[en]) - start
                except (TypeError, ValueError):
                    skipped_no_dur += 1
                    continue
                rows.append((start, dur, name, os.path.basename(path)))
    rows.sort(key=lambda t: t[0])
    if skipped_files:
        print(f"note: skipped {len(skipped_files)} csv(s) without kernel columns: "
              + ", ".join(os.path.basename(p) for p in skipped_files), file=sys.stderr)
    return rows, skipped_empty, skipped_no_dur


def decode_split(rows):
    """Index of the first decode row: after the largest start-to-start gap."""
    best_i, best_gap = 0, -1
    for i in range(1, len(rows)):
        gap = rows[i][0] - rows[i - 1][0]
        if gap > best_gap:
            best_gap, best_i = gap, i
    return best_i, best_gap


def sums(rows):
    per = defaultdict(lambda: [0, 0])  # name -> [count, ns]
    for _, dur, name, _ in rows:
        per[name][0] += 1
        per[name][1] += dur
    total_ns = sum(dur for _, dur, _, _ in rows)
    return per, total_ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-ms", type=float, default=0.05)
    ap.add_argument("--all", action="store_true", help="no phase split; whole trace")
    args = ap.parse_args()

    def expand(p):
        if os.path.isdir(p):
            got = sorted(glob.glob(os.path.join(p, "**", "*.csv"), recursive=True))
            if not got:
                sys.exit(f"ERROR: no *.csv under {p}")
            return got
        return [p]

    a_rows, a_empty, a_baddur = load(expand(args.a))
    b_rows, b_empty, b_baddur = load(expand(args.b))
    if not a_rows or not b_rows:
        sys.exit("ERROR: no kernel rows in one side")

    print(f"trace A = {args.a}  rows={len(a_rows)} (empty-name {a_empty}, bad-duration {a_baddur})")
    print(f"trace B = {args.b}  rows={len(b_rows)} (empty-name {b_empty}, bad-duration {b_baddur})")

    if args.all:
        a_dec, b_dec = a_rows, b_rows
        print("phase: whole trace (--all)")
    else:
        ia, ga = decode_split(a_rows)
        ib, gb = decode_split(b_rows)
        a_dec, b_dec = a_rows[ia:], b_rows[ib:]
        print(f"split A: first {ia} rows prefill, gap {ga / 1e6:.3f} ms, {len(a_dec)} decode rows")
        print(f"split B: first {ib} rows prefill, gap {gb / 1e6:.3f} ms, {len(b_dec)} decode rows")

    pa, ta = sums(a_dec)
    pb, tb = sums(b_dec)
    print(f"\ndecode kernel time: {args.label_a} {ta / 1e6:.2f} ms over {len(a_dec)} dispatches, "
          f"{args.label_b} {tb / 1e6:.2f} ms over {len(b_dec)} dispatches, "
          f"delta {(tb - ta) / 1e6:+.2f} ms ({(tb - ta) / ta * 100:+.2f}%)")
    print("NOTE: absolute times are inflated by tracing; only the per-symbol split is read.")

    names = set(pa) | set(pb)
    table = []
    for n in names:
        ca, na = pa.get(n, [0, 0])
        cb, nb = pb.get(n, [0, 0])
        d = (nb - na) / 1e6
        table.append((abs(d), n, ca, na / 1e6, ca / len(a_dec) if a_dec else 0.0,
                      cb, nb / 1e6, d))
    table.sort(reverse=True)

    print(f"\n{'kernel':52s} {'nA':>6s} {'msA':>9s} {'nB':>6s} {'msB':>9s} {'d_ms':>8s}")
    shown = 0
    for _, n, ca, ma, _, cb, mb, d in table:
        if abs(d) < args.min_ms:
            continue
        print(f"{n[:52]:52s} {ca:6d} {ma:9.2f} {cb:6d} {mb:9.2f} {d:+8.2f}")
        shown += 1
        if shown >= args.top:
            break
    if not shown:
        print(f"(no symbol differs by >= {args.min_ms} ms)")


if __name__ == "__main__":
    main()

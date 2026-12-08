#!/usr/bin/env python3
"""Join a ctxtax run's clocks.csv to its measured rounds and write clocks_by_point.txt.

The runner samples `pp_dpm_sclk` / `power1_average` / `gpu_busy_percent` every 0.5 s while a run
is in flight (`clocks.csv`); the eval stamps each measured round with epoch `start t=` and
`end t=` (`run.txt`). This script puts the two on one table so a receipt states the clock and
power its numbers were taken at — a condition `goss/BENCHMARKS.md` §1 requires and no earlier
`goss2` receipt carried.

Why it exists: the RX 6800's clocks cannot be locked from an unprivileged account
(`pp_dpm_sclk`/`pp_dpm_mclk` are read-only here), and `pp_dpm_mclk` reads **empty while the GPU
is busy**, so "MCLK policy auto" was the strongest statement the tree could make. `sclk` and
power are live; this records those.

usage: join_clocks.py <receipt-dir>    (writes <receipt-dir>/clocks_by_point.txt)
"""
import re
import statistics
import sys
from pathlib import Path


def read_clocks(path):
    rows = []
    with path.open() as f:
        next(f, None)
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) < 5 or not p[0]:
                continue
            try:
                epoch = float(p[0])
            except ValueError:
                continue
            m = re.match(r"(\d+)Mhz", p[2] or "")
            rows.append(
                {
                    "epoch": epoch,
                    "sclk": int(m.group(1)) if m else None,
                    "mclk": (p[3] or "").strip(),
                    "power_uw": int(p[4]) if p[4] else None,
                }
            )
    return rows


def read_events(run_txt):
    """[(populate, round, med_ms, t0, t1)] in run order.

    Handles both stamp dialects: `round r: start t=` / `end t=` (current eval), and receipts
    written before the start stamp existed, where a round's window is (previous stamp, its own).
    """
    points, opens, closes = [], {}, []
    pop = None
    with run_txt.open() as f:
        for line in f:
            m = re.search(r"--- populated (\d+) tokens .*t=(\d+\.\d+)", line)
            if m:
                pop = int(m.group(1))
                points.append((pop, float(m.group(2))))
                continue
            m = re.search(r"round (\d+): start t=(\d+\.\d+)", line)
            if m:
                opens[(pop, int(m.group(1)))] = float(m.group(2))
                continue
            m = re.search(r"round (\d+): med ([\d.]+) ms .*t=(\d+\.\d+)", line)
            if m:
                closes.append((pop, int(m.group(1)), float(m.group(2)), float(m.group(3))))

    point_t = dict(points)
    events, last = [], {}
    for pop, rnd, med, t_end in closes:
        # Old dialect has no start stamp: the window runs from the previous stamp of this
        # point (its header, for round 0) to this round's stamp.
        t_start = opens.get((pop, rnd), last.get(pop, point_t.get(pop, t_end - 1.0)))
        events.append((pop, rnd, med, t_start, t_end))
        last[pop] = t_end
    return events


def main():
    out = Path(sys.argv[1])
    clocks = read_clocks(out / "clocks.csv")
    events = read_events(out / "run.txt")
    lines = [
        "# sclk / power during each measured round, joined from clocks.csv on the eval's t= stamps",
        "# mclk is unreadable while the GPU is busy on this driver; 'empty' is that fact, not a join gap",
        f"{'populate':>8} {'round':>5} {'med_ms':>7} {'n':>4} "
        f"{'sclk_min':>8} {'sclk_med':>8} {'sclk_max':>8} {'pwr_max_W':>9}  mclk",
    ]
    for pop, rnd, med, t0, t1 in events:
        win = [c for c in clocks if t0 <= c["epoch"] <= t1]
        sclk = [c["sclk"] for c in win if c["sclk"]]
        power = [c["power_uw"] for c in win if c["power_uw"]]
        mclk = sorted({c["mclk"] for c in win if c["mclk"]})
        lines.append(
            f"{pop:>8} {rnd:>5} {med:>7.2f} {len(win):>4} "
            f"{min(sclk) if sclk else 0:>8} {int(statistics.median(sclk)) if sclk else 0:>8} "
            f"{max(sclk) if sclk else 0:>8} {max(power) / 1e6 if power else 0:>9.1f}  "
            f"{','.join(mclk) or 'empty'}"
        )
    text = "\n".join(lines) + "\n"
    (out / "clocks_by_point.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()

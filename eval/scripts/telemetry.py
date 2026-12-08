#!/usr/bin/env python3
"""RX 6800 hwmon/sysfs 0.2s telemetry sampler and CSV summarizer."""

from __future__ import annotations

import argparse
import csv
import os
import re
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_PCI_ADDR = "0000:0a:00.0"


def find_rx6800_device(pci_addr: str = DEFAULT_PCI_ADDR) -> Path:
    """Locate the DRM device sysfs directory for the target GPU PCI address."""
    drm_dir = Path("/sys/bus/pci/devices") / pci_addr / "drm"
    if not drm_dir.is_dir():
        raise FileNotFoundError(f"PCI DRM directory not found: {drm_dir}")
    for card in sorted(drm_dir.glob("card*")):
        dev = card / "device"
        if (dev / "mem_info_gtt_used").is_file():
            return dev
    raise FileNotFoundError(f"No DRM card*/device under {drm_dir}")


def find_hwmon_dir(dev_dir: Path) -> Path:
    hwmon_root = dev_dir / "hwmon"
    for hm in sorted(hwmon_root.glob("hwmon*")):
        if (hm / "power1_average").is_file():
            return hm
    raise FileNotFoundError(f"No hwmon directory with power1_average under {hwmon_root}")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _parse_sclk_mhz(pp_dpm_sclk: str) -> Optional[float]:
    for line in pp_dpm_sclk.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)\s*Mhz", line, flags=re.IGNORECASE)
            if m:
                return float(m.group(1))
    return None


def _read_int(path: Path) -> Optional[int]:
    txt = _read_text(path)
    if not txt:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def sample_once(dev_dir: Path, hm_dir: Path, t0: float) -> Dict[str, Any]:
    ts = round(time.time() - t0, 3)
    sclk = _parse_sclk_mhz(_read_text(dev_dir / "pp_dpm_sclk"))
    pwr_uw = _read_int(hm_dir / "power1_average")
    cap_uw = _read_int(hm_dir / "power1_cap")
    t_edge_mc = _read_int(hm_dir / "temp1_input")
    t_junc_mc = _read_int(hm_dir / "temp2_input")
    vram_b = _read_int(dev_dir / "mem_info_vram_used")
    gtt_b = _read_int(dev_dir / "mem_info_gtt_used")
    return {
        "ts_s": ts,
        "sclk_mhz": f"{sclk:.1f}" if sclk is not None else "",
        "power_w": f"{pwr_uw / 1e6:.3f}" if pwr_uw is not None else "",
        "power_cap_w": f"{cap_uw / 1e6:.3f}" if cap_uw is not None else "",
        "temp_edge_c": f"{t_edge_mc / 1e3:.2f}" if t_edge_mc is not None else "",
        "temp_junction_c": f"{t_junc_mc / 1e3:.2f}" if t_junc_mc is not None else "",
        "vram_used_bytes": str(vram_b) if vram_b is not None else "",
        "gtt_used_bytes": str(gtt_b) if gtt_b is not None else "",
    }


def summarize_csv(csv_path: Path) -> Dict[str, Any]:
    """Compute summary statistics from a telemetry CSV file."""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        raise ValueError(f"Telemetry CSV is empty: {csv_path}")

    def _floats(col: str) -> List[float]:
        out: List[float] = []
        for r in rows:
            v = (r.get(col) or "").strip()
            if v:
                out.append(float(v))
        return out

    def _ints(col: str) -> List[int]:
        out: List[int] = []
        for r in rows:
            v = (r.get(col) or "").strip()
            if v:
                out.append(int(v))
        return out

    sclks = _floats("sclk_mhz")
    pwrs = _floats("power_w")
    caps = _floats("power_cap_w")
    edges = _floats("temp_edge_c")
    juncs = _floats("temp_junction_c")
    vrams = _ints("vram_used_bytes")
    gtts = _ints("gtt_used_bytes")

    return {
        "samples": len(rows),
        "power_cap_w": round(statistics.median(caps), 1) if caps else None,
        "sclk_med_mhz": round(statistics.median(sclks), 1) if sclks else None,
        "sclk_max_mhz": round(max(sclks), 1) if sclks else None,
        "power_med_w": round(statistics.median(pwrs), 2) if pwrs else None,
        "power_mean_w": round(statistics.mean(pwrs), 2) if pwrs else None,
        "power_max_w": round(max(pwrs), 2) if pwrs else None,
        "temp_edge_max_c": round(max(edges), 1) if edges else None,
        "temp_junction_max_c": round(max(juncs), 1) if juncs else None,
        "pre_vram_bytes": vrams[0] if vrams else None,
        "post_vram_bytes": vrams[-1] if vrams else None,
        "pre_gtt_bytes": gtts[0] if gtts else None,
        "post_gtt_bytes": gtts[-1] if gtts else None,
        "gtt_delta_bytes": (gtts[-1] - gtts[0]) if len(gtts) >= 1 else None,
    }


def run_logger(args: argparse.Namespace) -> int:
    dev_dir = Path(args.drm_device) if args.drm_device else find_rx6800_device(args.pci_addr)
    hm_dir = Path(args.hwmon_dir) if args.hwmon_dir else find_hwmon_dir(dev_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stop = False

    def _handle(_sig: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    fields = [
        "ts_s",
        "sclk_mhz",
        "power_w",
        "power_cap_w",
        "temp_edge_c",
        "temp_junction_c",
        "vram_used_bytes",
        "gtt_used_bytes",
    ]
    t0 = time.time()
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        f.flush()
        while not stop:
            row = sample_once(dev_dir, hm_dir, t0)
            writer.writerow(row)
            f.flush()
            time.sleep(args.interval)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="Output CSV path when logging")
    ap.add_argument("--interval", type=float, default=0.2, help="Polling interval in seconds")
    ap.add_argument("--pci-addr", default=os.environ.get("GOSS_PCI_ADDR", DEFAULT_PCI_ADDR))
    ap.add_argument("--drm-device", default=None)
    ap.add_argument("--hwmon-dir", default=None)
    ap.add_argument("--summarize", default=None, help="Summarize an existing telemetry CSV")
    args = ap.parse_args()
    if args.summarize:
        import json
        print(json.dumps(summarize_csv(Path(args.summarize)), indent=2))
        return 0
    if not args.out:
        ap.error("--out is required unless --summarize is passed")
    return run_logger(args)


if __name__ == "__main__":
    raise SystemExit(main())

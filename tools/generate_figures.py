#!/usr/bin/env python3
"""Generate clean, self-contained SVG benchmark plots from certified 197W/-75mV data."""
from __future__ import annotations

import html
from pathlib import Path
from typing import List, Sequence, Tuple

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

PALETTE = {
    "blue": "#2563eb",
    "teal": "#0d9488",
    "amber": "#d97706",
    "purple": "#7c3aed",
    "rose": "#e11d48",
    "slate": "#475569",
    "ink": "#0f172a",
    "muted": "#64748b",
    "grid": "#e2e8f0",
    "bg": "#ffffff",
    "card": "#f8fafc",
}


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def svg_header(w: int, h: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(title)}">',
        f'  <rect width="{w}" height="{h}" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["grid"]}" stroke-width="1"/>',
        f'  <text x="32" y="34" font-family="{FONT}" font-size="18" font-weight="700" fill="{PALETTE["ink"]}">{esc(title)}</text>',
        f'  <text x="32" y="54" font-family="{FONT}" font-size="12" fill="{PALETTE["muted"]}">{esc(subtitle)}</text>',
    ]


def svg_footer(lines: List[str], w: int, h: int, footnote: str) -> str:
    lines.append(
        f'  <text x="32" y="{h - 14}" font-family="{FONT}" font-size="10.5" fill="{PALETTE["muted"]}">{esc(footnote)}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def draw_legend(lines: List[str], items: Sequence[Tuple[str, str]], x0: int, y0: int, col_w: int = 165) -> None:
    for idx, (label, color) in enumerate(items):
        x = x0 + (idx % 4) * col_w
        y = y0 + (idx // 4) * 20
        lines.append(f'  <rect x="{x}" y="{y - 10}" width="12" height="12" rx="2.5" fill="{color}"/>')
        lines.append(f'  <text x="{x + 18}" y="{y}" font-family="{FONT}" font-size="11.5" fill="{PALETTE["ink"]}">{esc(label)}</text>')


def make_prefill_vs_context() -> str:
    w, h = 860, 440
    lines = svg_header(
        w, h,
        "Prefill Throughput vs. Context Tranche",
        "Raw engine prefill speed (tok/s) with 0 GiB host-to-device paging across 4K, 16K, and 64K tokens",
    )
    series = [
        ("a4-dflash (W4A4 PV3)", PALETTE["blue"], [1279.0, 1033.4, 857.7]),
        ("vnext (W4A4 + MLA)", PALETTE["teal"], [808.5, 645.7, 604.3]),
        ("oracle (W4A8 FP32 P@V)", PALETTE["amber"], [767.3, 648.1, 555.5]),
        ("nl4-precision (NL4 W4A8)", PALETTE["purple"], [543.5, 481.7, 430.3]),
        ("mallard (Obit-Mallard MLA)", PALETTE["rose"], [735.6, 420.1, 338.2]),
    ]
    draw_legend(lines, [(n, c) for n, c, _ in series], 32, 82, col_w=195)

    px, py, pw, ph = 84, 125, 730, 245
    y_max = 1400.0
    for tick in (0, 350, 700, 1050, 1400):
        yy = py + ph - (tick / y_max) * ph
        lines.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{PALETTE["muted"]}">{tick}</text>')
    lines.append(f'  <text x="20" y="{py + ph / 2:.1f}" transform="rotate(-90 20 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{PALETTE["slate"]}">Prefill throughput (tok/s)</text>')

    xs = [px + 110, px + pw / 2, px + pw - 110]
    labels = ["4K tokens", "16K tokens", "64K tokens"]
    for x, lbl in zip(xs, labels):
        lines.append(f'  <line x1="{x:.1f}" y1="{py}" x2="{x:.1f}" y2="{py + ph}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'  <text x="{x:.1f}" y="{py + ph + 22}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">{lbl}</text>')

    for idx, (name, color, vals) in enumerate(series):
        pts = [(xs[i], py + ph - (vals[i] / y_max) * ph) for i in range(3)]
        path_d = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
        lines.append(f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for i, (x, y) in enumerate(pts):
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>')
            dy = -10 if idx != 2 or i != 1 else 15
            if name.startswith("mallard") and i == 0:
                dy = 15
            lines.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="600" fill="{color}">{vals[i]:.0f}</text>')

    return svg_footer(
        lines, w, h,
        "RX 6800 (gfx1030) · 197 W / -75 mV · gtt_delta = 0 B · corpus_ext_131k · vnext 128K prefill also measured 594.1 tok/s (0 GiB H2D)."
    )


def make_decode_scaling_and_n() -> str:
    w, h = 860, 440
    lines = svg_header(
        w, h,
        "Raw Decode Throughput by Context Length & Draft Verify Width (N)",
        "Comparing active KV window (a=16K vs a=8K) on a4-dflash and compressed MLA on vnext",
    )
    bars = [
        ("a4-dflash (a=16K)", PALETTE["blue"]),
        ("a4-dflash (a=8K)", PALETTE["teal"]),
        ("vnext (MLA)", PALETTE["amber"]),
    ]
    draw_legend(lines, bars, 32, 82, col_w=180)

    panels = [
        ("N=1 (unspeculated)", [(30.11, 30.08, 25.77), (27.97, 29.24, 25.42), (27.85, 29.09, 25.20)], 40.0),
        ("N=4 (tree verify)", [(113.12, 113.10, 91.18), (96.87, 106.92, 89.93), (95.55, 105.48, 89.07)], 140.0),
        ("N=8 (tree verify)", [(198.72, 198.65, 153.61), (150.22, 175.83, 151.66), (147.41, 172.73, 149.67)], 220.0),
    ]
    panel_w = 245
    panel_gap = 28
    px0, py, ph = 46, 128, 240
    ctxs = ("4K", "16K", "64K")

    for pidx, (ptitle, groups, ymax) in enumerate(panels):
        px = px0 + pidx * (panel_w + panel_gap)
        lines.append(f'  <rect x="{px}" y="{py - 18}" width="{panel_w}" height="{ph + 48}" rx="8" fill="{PALETTE["card"]}" stroke="{PALETTE["grid"]}"/>')
        lines.append(f'  <text x="{px + panel_w / 2:.1f}" y="{py - 2}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{PALETTE["ink"]}">{esc(ptitle)}</text>')
        for frac in (0.25, 0.5, 0.75, 1.0):
            yy = py + ph * (1 - frac) + 12
            lines.append(f'  <line x1="{px + 28}" y1="{yy:.1f}" x2="{px + panel_w - 10}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        base_y = py + ph + 12
        lines.append(f'  <line x1="{px + 28}" y1="{base_y}" x2="{px + panel_w - 10}" y2="{base_y}" stroke="{PALETTE["slate"]}" stroke-width="1"/>')

        gw = (panel_w - 44) / 3
        bw = 16
        for gidx, vals in enumerate(groups):
            gx = px + 34 + gidx * gw
            lines.append(f'  <text x="{gx + 26:.1f}" y="{base_y + 16}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="{PALETTE["slate"]}">{ctxs[gidx]}</text>')
            for bidx, val in enumerate(vals):
                bh = (val / ymax) * (ph - 12)
                bx = gx + bidx * (bw + 3)
                by = base_y - bh
                color = bars[bidx][1]
                lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{color}"/>')
                lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="{PALETTE["ink"]}">{val:.0f}</text>')

    return svg_footer(
        lines, w, h,
        "RX 6800 (gfx1030) · 197 W / -75 mV · --steps 16, 0 paging misses. Halving active window (16K -> 8K) restores +17% raw N=8 verify speed at 64K."
    )


def make_quality_vs_vram() -> str:
    w, h = 860, 450
    lines = svg_header(
        w, h,
        "Quantization & Long-Context Quality (BF16-Teacher KLD, Lower is Better)",
        "Promoting v0.5 GPTQ + W4_H1024 v2 cut 2K KLD by 44.2% at identical speed and saved 325.9 MiB VRAM vs W8_ROW head",
    )
    draw_legend(lines, [("2K 3-domain mean KLD (vs BF16)", PALETTE["blue"]), ("64K matched-tail KLD (vs oracle dense)", PALETTE["teal"])], 32, 82, col_w=275)

    rows = [
        ("nl4-precision (NL4 v2 + W8_ROW)", 0.053857, 0.017531),
        ("oracle (W4 + W8_ROW + FP32 P@V)", 0.076490, None),
        ("v0.5 + W8_ROW (control)", 0.079500, 0.023639),
        ("a4-dflash v2 (v0.5 + W4_H1024)", 0.082524, 0.026774),
        ("vnext v2 (v0.5 + W4_H1024 + MLA)", 0.143432, 0.069452),
        ("a4-dflash v0 (RTN trunk)", 0.147790, 0.040953),
        ("vnext v0 (RTN trunk + MLA)", 0.191464, 0.078573),
    ]
    px, py, pw = 275, 118, 520
    row_h = 41
    kmax = 0.21
    for t in (0.0, 0.05, 0.10, 0.15, 0.20):
        xx = px + (t / kmax) * pw
        lines.append(f'  <line x1="{xx:.1f}" y1="{py - 8}" x2="{xx:.1f}" y2="{py + len(rows) * row_h - 6}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{xx:.1f}" y="{py + len(rows) * row_h + 10}" text-anchor="middle" font-family="{MONO}" font-size="10.5" fill="{PALETTE["muted"]}">{t:.2f}</text>')

    for idx, (label, k2, k64) in enumerate(rows):
        yy = py + idx * row_h
        is_hi = "a4-dflash v2" in label or "nl4-precision" in label
        weight = "700" if is_hi else "500"
        lines.append(f'  <text x="{px - 10}" y="{yy + 14}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="{weight}" fill="{PALETTE["ink"]}">{esc(label)}</text>')
        w2 = (k2 / kmax) * pw
        lines.append(f'  <rect x="{px}" y="{yy + 2}" width="{w2:.1f}" height="12" rx="2" fill="{PALETTE["blue"]}"/>')
        lines.append(f'  <text x="{px + w2 + 6:.1f}" y="{yy + 12}" font-family="{MONO}" font-size="10.5" fill="{PALETTE["blue"]}">{k2:.4f}</text>')
        if k64 is not None:
            w64 = (k64 / kmax) * pw
            lines.append(f'  <rect x="{px}" y="{yy + 17}" width="{w64:.1f}" height="12" rx="2" fill="{PALETTE["teal"]}"/>')
            lines.append(f'  <text x="{px + w64 + 6:.1f}" y="{yy + 27}" font-family="{MONO}" font-size="10.5" fill="{PALETTE["teal"]}">{k64:.4f}</text>')
        else:
            lines.append(f'  <text x="{px + 4}" y="{yy + 27}" font-family="{FONT}" font-size="10" font-style="italic" fill="{PALETTE["muted"]}">64K dense reference baseline (0.0000)</text>')

    return svg_footer(
        lines, w, h,
        "2K KLD averaged over code_2k, prose_2k, math_real_2k vs BF16 teacher; 64K matched-tail on corpus_ext_131k. All builds pass 10/10 64K+128K needles."
    )


def make_speculative_by_workload() -> str:
    w, h = 860, 455
    lines = svg_header(
        w, h,
        "Live HTTP Decode Throughput by Workload & Speculative Stack",
        "Throughput depends strongly on domain predictability and acceptance length (tau); HumanEval reaches 137.5 tok/s",
    )
    workloads = [
        ("code (812 tok prompt)", PALETTE["blue"]),
        ("prose (996 tok prompt)", PALETTE["teal"]),
        ("d32k (39,458 tok prompt)", PALETTE["amber"]),
    ]
    draw_legend(lines, workloads, 32, 82, col_w=210)

    builds = [
        ("oracle (no spec)", (28.01, 27.98, 25.81), "tau=1.0"),
        ("minimal (SAM)", (35.57, 35.16, 48.31), "tau=1.2-1.9"),
        ("vnext v2 (MALL-DMTP)", (45.27, 44.46, 46.42), "262K-capable"),
        ("nl4-precision (MTP)", (55.90, 56.02, 59.20), "tau=2.4-3.0"),
        ("a4-mtp (MTP)", (63.28, 62.94, 80.27), "tau=2.3-3.7"),
        ("nl4 + DFlash2", (70.00, 79.50, 69.22), "tau=3.1-3.8"),
        ("a4-dflash v2", (90.53, 89.88, 75.85), "tau=3.6-3.7"),
    ]
    px, py, pw, ph = 64, 125, 760, 250
    ymax = 110.0
    for tick in (0, 25, 50, 75, 100):
        yy = py + ph - (tick / ymax) * ph
        lines.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{PALETTE["muted"]}">{tick}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{PALETTE["slate"]}">Live HTTP decode (tok/s)</text>')
    base_y = py + ph
    lines.append(f'  <line x1="{px}" y1="{base_y}" x2="{px + pw}" y2="{base_y}" stroke="{PALETTE["slate"]}" stroke-width="1"/>')

    gw = pw / len(builds)
    bw = 20
    for gidx, (bname, vals, sub) in enumerate(builds):
        gx = px + gidx * gw + 18
        for bidx, val in enumerate(vals):
            bh = (val / ymax) * ph
            bx = gx + bidx * (bw + 3)
            by = base_y - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{workloads[bidx][1]}"/>')
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{PALETTE["ink"]}">{val:.0f}</text>')
        cx = gx + 33
        lines.append(f'  <text x="{cx:.1f}" y="{base_y + 18}" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="600" fill="{PALETTE["ink"]}">{esc(bname)}</text>')
        lines.append(f'  <text x="{cx:.1f}" y="{base_y + 33}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{PALETTE["muted"]}">{esc(sub)}</text>')

    # Callout badge
    lines.append(f'  <rect x="575" y="128" width="245" height="44" rx="6" fill="#eff6ff" stroke="#93c5fd"/>')
    lines.append(f'  <text x="587" y="146" font-family="{FONT}" font-size="11" font-weight="700" fill="{PALETTE["blue"]}">HumanEval 164 (a4-dflash): 137.5 tok/s</text>')
    lines.append(f'  <text x="587" y="162" font-family="{FONT}" font-size="10.5" fill="{PALETTE["slate"]}">161/164 pass (98.17%), mean tau = 5.65</text>')

    return svg_footer(
        lines, w, h,
        "RX 6800 (gfx1030) · 197 W / -75 mV · bin/goss-server greedy HTTP parity verified (a4-dflash == a4-mtp == minimal SHA-256 bit-exact)."
    )


def make_power_and_undervolt_cliff() -> str:
    w, h = 860, 420
    lines = svg_header(
        w, h,
        "Power Cap & Undervolt Efficiency vs. Silent Numerical Corruption Cliff",
        "197 W / -75 mV beats warm 215 W / 0 mV (+11.5–13.2% tok/W), while -95 mV causes silent bit flips with zero GPU crashes",
    )

    # Left card: Normalized speed / wall-clock efficiency
    lines.append(f'  <rect x="32" y="84" width="440" height="288" rx="8" fill="{PALETTE["card"]}" stroke="{PALETTE["grid"]}"/>')
    lines.append(f'  <text x="50" y="108" font-family="{FONT}" font-size="13" font-weight="700" fill="{PALETTE["ink"]}">Operating Point Sweep (a4-dflash, PR3)</text>')

    envelopes = [
        ("215 W / 0 mV (stock)", 822.68, 134.38, "94.0 °C", PALETTE["slate"]),
        ("215 W / -75 mV", 854.31, 137.15, "208–210 W", PALETTE["teal"]),
        ("197 W / -75 mV (standing)", 853.32, 135.53, "91.0 °C (-18 W)", PALETTE["blue"]),
    ]
    px, py, pw = 54, 132, 385
    for idx, (lbl, pf64, dec8, note, color) in enumerate(envelopes):
        yy = py + idx * 72
        lines.append(f'  <text x="{px}" y="{yy}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{PALETTE["ink"]}">{esc(lbl)}</text>')
        lines.append(f'  <text x="{px + pw}" y="{yy}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{PALETTE["muted"]}">{esc(note)}</text>')
        # 64K PV3 bar (scale 900)
        w_pf = (pf64 / 920.0) * (pw - 90)
        lines.append(f'  <rect x="{px}" y="{yy + 8}" width="{w_pf:.1f}" height="15" rx="2.5" fill="{color}"/>')
        lines.append(f'  <text x="{px + w_pf + 6:.1f}" y="{yy + 20}" font-family="{MONO}" font-size="10.5" fill="{color}">{pf64:.1f} tok/s (64K PF)</text>')
        # N=8 bar (scale 160)
        w_dec = (dec8 / 160.0) * (pw - 130)
        lines.append(f'  <rect x="{px}" y="{yy + 28}" width="{w_dec:.1f}" height="15" rx="2.5" fill="{color}" opacity="0.72"/>')
        lines.append(f'  <text x="{px + w_dec + 6:.1f}" y="{yy + 40}" font-family="{MONO}" font-size="10.5" fill="{PALETTE["slate"]}">{dec8:.1f} tok/s (N=8 dec)</text>')

    lines.append(f'  <text x="54" y="356" font-family="{FONT}" font-size="11" font-weight="600" fill="{PALETTE["blue"]}">HumanEval 164 wall-clock: 1,137.8 s (215W/0mV) -&gt; 983.5 s (-13.6%)</text>')

    # Right card: Undervolt safety & silent-flip boundary
    lines.append(f'  <rect x="492" y="84" width="336" height="288" rx="8" fill="{PALETTE["card"]}" stroke="{PALETTE["grid"]}"/>')
    lines.append(f'  <text x="510" y="108" font-family="{FONT}" font-size="13" font-weight="700" fill="{PALETTE["ink"]}">Undervolt Parity Boundary (197 W)</text>')
    steps = [
        ("0 mV to -50 mV", "Conservative safe zone (+35 mV margin)", "#16a34a", "#dcfce7"),
        ("-65 mV to -75 mV", "Standing testbed cap (+10 mV margin)", PALETTE["blue"], "#dbeafe"),
        ("-85 mV", "Highest bit-exact pass on PR4 PV3", PALETTE["amber"], "#fef3c7"),
        ("-95 mV", "SILENT LOGIT HASH FLIP (zero crashes!)", PALETTE["rose"], "#ffe4e6"),
    ]
    for idx, (mv, desc, fg, bg) in enumerate(steps):
        sy = 128 + idx * 56
        lines.append(f'  <rect x="510" y="{sy}" width="300" height="44" rx="6" fill="{bg}" stroke="{fg}" stroke-width="1.2"/>')
        lines.append(f'  <text x="522" y="{sy + 18}" font-family="{MONO}" font-size="12" font-weight="700" fill="{fg}">{esc(mv)}</text>')
        lines.append(f'  <text x="522" y="{sy + 35}" font-family="{FONT}" font-size="11" fill="{PALETTE["ink"]}">{esc(desc)}</text>')
    lines.append(f'  <text x="510" y="358" font-family="{FONT}" font-size="10.5" fill="{PALETTE["muted"]}">Lesson: hardware tuning requires parity verification, not just crash tests.</text>')

    return svg_footer(
        lines, w, h,
        "Measured on reference RX 6800 (gfx1030, 0x73bf). Undervolt margins are silicon-specific; validate per card with bin/goss-eval."
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "prefill_vs_context.svg": make_prefill_vs_context(),
        "decode_scaling_and_n.svg": make_decode_scaling_and_n(),
        "quality_vs_vram.svg": make_quality_vs_vram(),
        "speculative_by_workload.svg": make_speculative_by_workload(),
        "power_and_undervolt_cliff.svg": make_power_and_undervolt_cliff(),
    }
    for name, svg in outputs.items():
        (OUT_DIR / name).write_text(svg, encoding="utf-8")
    print(f"[generate_figures] Wrote {len(outputs)} SVG figures to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Certified Benchmarks (`197 W / -75 mV`)

All certification measurements in this document were executed on a single AMD Radeon RX 6800 (`gfx1030`, `16,185 MiB` usable VRAM) under the standing **`197 W` power cap + `-75 mV` undervolt** (`0 BOOTUP_DEFAULT / auto`, `sclk_med = 2320 MHz`, `temp_junc_max <= 91.0 °C`, `gtt_delta = 0 B`, `0.2 s` sysfs telemetry via [`eval/scripts/telemetry.py`](../eval/scripts/telemetry.py)). Detailed per-window logs and attribution notes live in [`BRANCH6_EVAL_AND_CERTIFICATION.md`](BRANCH6_EVAL_AND_CERTIFICATION.md).

---

## 1. Measurement & Statistical Discipline

- **Noise floor & pairing:** Single-run throughput differences below `3%` are within run-to-run variance unless measured in a same-lease ABBA pair. Downstream A/B comparisons report Wilson 95% confidence intervals and exact two-sided McNemar `p` values ([`eval/scripts/eval_stats.py`](../eval/scripts/eval_stats.py)).
- **Zero train/eval overlap:** `0` shared 16-grams between calibration sets and active KLD/PPL benchmarks ([`DATA_AND_PROVENANCE.md`](DATA_AND_PROVENANCE.md)).
- **Negative controls & quarantine:** `goss-eval --neg-ctrl` verifies zero-logit failure and 1-token prefix sensitivity; `goss-bench-eval --self-check` verified batched-vs-sequential HellaSwag parity (`delta = 0.000000e+00`); quarantined reference benchmarks (`json_real_2k`, `needle_128k` KLD, `math_cot_2k`, `code24`, `corpus_64k_v1`) are rejected at runtime.

---

## 2. Quantization & Long-Context Fidelity (`bin/goss-eval`)

![Quantization and long-context quality](figures/quality_vs_vram.svg)

### 2K 3-Domain BF16-Teacher KLD & PPL (`code_2k`, `prose_2k`, `math_real_2k`)

Precision monotonicity gate (`nl4-precision < oracle < a4-dflash`): **PASS**.

| Build | Trunk / Attention / Head | `code_2k` KLD / PPL | `prose_2k` KLD / PPL | `math_real_2k` KLD / PPL | 3-Domain Mean KLD | Mean PPL |
|---|---|---:|---:|---:|---:|---:|
| **`nl4-precision`** | `NL4 v2` + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.020585` / `4.6845` | `0.128837` / `1.3470` | `0.012149` / `2.0463` | **`0.053857`** | **`2.6926`** |
| **`oracle`** | `W4` + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.026620` / `4.8243` | `0.177887` / `1.4171` | `0.024962` / `2.0409` | `0.076490` | `2.7608` |
| `v0.5 + W8_ROW` *(control)* | `v0.5 W4` + `W4A4` `PV3` + `W8_ROW` | — | — | — | `0.079500` | `2.7775` |
| **`a4-dflash`** *(promoted v2)* | `v0.5 W4_H1024` + `W4A4` `PV3` | `0.035163` / — | `0.179359` / — | `0.033050` / — | **`0.082524`** | `2.7899` |
| **`vnext`** *(promoted v2)* | `v0.5 W4_H1024` + `vnext-mla` + `W8o` + `PV3` | — | `0.273474` / — | — | **`0.143432`** | — |
| **`mallard`** *(cross-base)* | `Obit-Mallard` `W4_H1024` + `w8mla` + `W8o` + `PV3` | `0.076879` / `4.7499` | `0.337197` / `1.6236` | `0.057800` / `2.0690` | `0.157292` | `2.8142` |

*Notes:*
1. Promoting the spliced `v0.5 + W4_H1024` v2 trunk (`daisyrose-27b-w4h1024-p1g.goss`, SHA-256 `21a14dbd...`) reduced `a4-dflash` 2K mean KLD by **`-44.2%`** (`0.147790 -> 0.082524`) and `vnext` 2K mean KLD by **`-25.1%`** (`0.191464 -> 0.143432`) compared to the earlier `v0` RTN trunk.
2. `mallard` is trained from `Obit-Mallard-1.0-27B`, so its KLD vs `DaisyRose-27B` BF16 teacher logits is a cross-model reference rather than pure quantization error.

### 64K Matched-Tail KLD & 64K / 128K Cloze Needles

Corpus: `corpus_ext_131k` (`--tranche 65536 --match-tail 128000 --score-len 512`, reference: `oracle` dense).

| Build | `active` / `sparse` | 64K KLD | `P95` / `Top1` | 64K PPL | 64K Prefill (`H2D`) | `64K` Needles | `128K` Needles (`H2D`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** *(dense ref)* | `dense` (`pool=81920`) | `0.000000` (ref) | `0.0000` / `512/512` | `2.0612` | `402.5 tok/s` (`0.00 GiB`) | **`5/5`** | — |
| **`nl4-precision`** | `16384` / `16384` | **`0.017531`** | `0.0784` / `483/512` | **`2.0407`** | `430.6 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (`1.284 GiB`) |
| `v0.5 + W8_ROW` *(control)* | `16384` / `16384` | `0.023639` | — / `486/512` | — | — | **`5/5`** | **`5/5`** |
| **`a4-dflash`** *(promoted v2, `a=16K`)* | `16384` / `16384` | **`0.026774`** | `0.0904` / `484/512` | — | **`859.6 tok/s`** (`0.00 GiB`) | **`5/5`** | **`5/5`** |
| **`a4-dflash`** *(`v0`, `a=8K`)* | `8192` / `16384` | `0.047463` | `0.2077` / `475/512` | `2.0800` | **`858.5 tok/s`** (`0.00 GiB`) | **`5/5`** | **`5/5`** (`0.622 GiB`) |
| **`vnext`** *(promoted v2)* | `MLA idx_i8=1 blk=8` | `0.069452` | — / `467/512` | — | `609.0 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (**`0.000 GiB`**) |
| **`mallard`** *(cross-base)* | `MLA active=4096` | `0.065688` | `0.3025` / `467/512` | `2.0765` | `338.8 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (**`0.000 GiB`**) |

*(Additionally, `vnext` `128K` prefill (`126,221` tokens) measured `594.1 tok/s` with `0.00 GiB` H2D and `5/5` 128K needles in Branch 4.)*

---

## 3. Raw Engine Prefill & Decode Matrix (`bin/goss-eval --bench-speed`)

![Prefill throughput vs context tranche](figures/prefill_vs_context.svg)
![Raw decode scaling by context and verify width](figures/decode_scaling_and_n.svg)

Measured with `--steps 16`, `0` host paging misses (`corpus_ext_131k`):

| Build | `4K` Prefill (`tok/s`) | `16K` Prefill (`tok/s`) | `64K` Prefill (`tok/s`) | `4K` `N=1 / 4 / 8` (`tok/s`) | `16K` `N=1 / 4 / 8` (`tok/s`) | `64K` `N=1 / 4 / 8` (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **`a4-dflash` (`a=16K`)** | `1279.0` | `1033.4` | **`857.7`** | `30.11 / 113.12 / 198.72` | `27.97 / 96.87 / 150.22` | `27.85 / 95.55 / 147.41` |
| **`a4-dflash` (`a=8K`)** | `1279.5` | `1033.5` | **`857.5`** | `30.08 / 113.10 / 198.65` | `29.24 / 106.92 / 175.83` | `29.09 / 105.48 / 172.73` |
| **`vnext`** | `808.5` | `645.7` | `604.3` | `25.77 / 91.18 / 153.61` | `25.42 / 89.93 / 151.66` | `25.20 / 89.07 / 149.67` |
| **`mallard`** | `735.6` | `420.1` | `338.2` | `24.73 / 86.53 / 143.20` | `24.28 / 84.12 / 138.53` | `23.31 / 78.58 / 125.95` |
| **`oracle`** | `767.3` | `648.1` | `555.5` | `27.57 / 104.74 / 186.44` | `25.85 / 91.29 / 146.01` | `25.85 / 90.16 / 143.11` |
| **`nl4-precision`** | `543.5` | `481.7` | `430.3` | `26.79 / 100.18 / 175.96` | `25.24 / 87.80 / 139.03` | `25.17 / 86.96 / 136.72` |

*Post-promotion spot check (`a4-dflash` `v0.5+W4_H1024`, `a=16K`): `859.6 tok/s` `64K` prefill, `147.6 tok/s` `N=8` @ `64K`.*

---

## 4. Live HTTP Server Throughput, Parity & CPU Sampler (`bin/goss-server`)

![Live HTTP decode throughput by workload](figures/speculative_by_workload.svg)
![Power cap, undervolt efficiency, and silent-flip cliff](figures/power_and_undervolt_cliff.svg)

All 7 presets passed `/health`, `tests/http/goss2_stage4_http.py --short`, and round-0 == round-1 greedy SHA-256 determinism (`NO_SHA256=1`, `197 W / -75 mV`). `a4-dflash == a4-mtp == minimal` produced 3/3 bit-exact greedy SHA-256 parity across `code` (`812` tok), `prose` (`996` tok), and `d32k` (`39,458` tok).

| Preset | `ctx` / `pool` / `active` | `spec_mode` (`max_draft`) | Free VRAM | `code` PF / Dec (`tau`) | `prose` PF / Dec (`tau`) | `d32k` PF / Dec (`tau`) |
|---|---|---|---:|---|---|---|
| **`a4-dflash`** *(promoted v2)* | `163840` / `65536` / `16384` | `dflash2+sam` (`7`) | `464.0 MiB` | `800.9` / **`90.53`** (`3.606`) | `887.4` / **`89.88`** (`3.606`) | `868.7` / **`75.85`** (`3.710`) |
| **`a4-mtp`** *(`v0` Win 3)* | `163840` / `90112` / `16384` | `mtp+sam` (`7`) | `400.0 MiB` | `841.4` / `63.28` (`2.349`) | `911.3` / `62.94` (`2.327`) | `867.0` / **`80.27`** (`3.657`) |
| **`mallard`** *(Win 3)* | `131072` / `40960` / `4096` | `dflash2+sam` (`7`) | `750.0 MiB` | `707.8` / `73.36` (`3.368`) | `738.3` / `68.23` (`3.122`) | `365.8` / `72.02` (`4.129`) |
| **`vnext`** *(promoted v2)* | `131072` / `40960` / `16384` | `mall-dmtp+mtp+sam` (`3`) | `1688.0 MiB` | `—` / `45.27` | `—` / `44.46` | `—` / `46.42` |
| **`oracle`** *(Win 3)* | `163840` / `81920` / `16384` | `none` (`7`) | `488.0 MiB` | `612.3` / `28.01` (`1.000`) | `650.4` / `27.98` (`1.000`) | `562.3` / `25.81` (`1.000`) |
| **`nl4-precision`** *(Win 3)* | `163840` / `73728` / `16384` | `mtp+sam` (`7`) | `496.0 MiB` | `478.5` / `55.90` (`2.393`) | `501.0` / `56.02` (`2.415`) | `434.7` / `59.20` (`3.012`) |
| **`nl4-precision + DFlash2`** *(opt-in)* | `163840` / `53248` / `16384` | `dflash2+sam` (`7`) | `424.0 MiB` | — / **`70.00`** (`3.122`) | — / **`79.50`** (`3.556`) | — / **`69.22`** (`3.821`) |
| **`minimal`** *(`v0` Win 3)* | `163840` / `94208` / `16384` | `sam` (`7`) | `500.0 MiB` | `826.4` / `35.57` (`1.185`) | `897.9` / `35.16` (`1.169`) | `864.1` / `48.31` (`1.869`) |

*Additional HTTP & CPU fast-path highlights:*
- **OpenAI API contract & stochastic sampling (`tests/http/test_api_contract.py`):** PASS on `a4-dflash` (`Q-5`: `161.0 tok/s`, `pure top-p`: `104.7 tok/s`), `vnext` (`43.8` / `43.6 tok/s`), and `nl4-precision` (`65.7` / `66.9 tok/s`).
- **`GossSampler` CPU microbenchmark (`[8, 135400]` real logits):** `6.76x` (`2.060 -> 0.305 ms`) on `Q-5` and `26.92x` (`9.545 -> 0.355 ms`) on `pure top-p`, with `0` ID diffs and `max_dp = 0.00e+00`.
- **`vnext` `262K` full-VRAM HTTP cert (Branch 4):** `CTX=262144 POOL=16384`, `358.0 MiB` free VRAM, `cached=96` multi-turn reuse (`55.39 tok/s`), `goss2_stage4_http.py --short` PASS.

---

## 5. Downstream Quality & Agentic Benchmarks

### Paired HellaSwag (`bin/goss-bench-eval`, `N = 500` tasks / `2,000` cases)

`--self-check` (`a4-dflash` `t00000e0`): `batched=3.93793459` vs `seq=3.93793459` (`delta = 0.000000e+00`).

| Arm | Correct / Total | Accuracy | Wilson 95% CI | Notes |
|---|---:|---:|---:|---|
| **`nl4-precision`** | `356 / 500` | **`71.20%`** | `[67.08, 75.00]` | Highest accuracy; `p = 0.1338` vs `a4-dflash` v2 |
| `v0.5 + W8_ROW` *(control)* | `351 / 500` | `70.20%` | `[66.05, 74.04]` | `p = 0.3593` vs `nl4-precision` |
| **`vnext`** *(`v0`)* | `349 / 500` | `69.80%` | `[65.64, 73.66]` | — |
| **`a4-dflash`** *(promoted v2)* | `348 / 500` | `69.60%` | `[65.43, 73.47]` | `p = 1.0000` vs `v0` (`347/500 = 69.40%`) |

### Full HumanEval (`164/164`) (`a4-dflash`)

*Measured in Window 4 on `a4-dflash` (`v0`); post-certification promotion of `v0.5 + W4_H1024` preserves identical speed while cutting 2K/64K KLD by `44%` / `35%`.*

- **HumanEval (`164` tasks, `reasoning_effort=medium`, `thinking_budget=4096`, `max_tokens=6144`, `temperature=0.0`):**
  - **`161 / 164` (`98.17%`, Wilson 95% CI `[94.76%, 99.38%]`)**
  - `mean_decode_tok_s = 137.53` (`median 137.08`), `mean_spec_tau = 5.647`, `7,571` SAM hits, `0` budget/length truncations, `983.54 s` wall (`-13.6%` faster than `1,137.76 s` at `215 W / 0 mV`).

### Paired 30-Item IFBench & GPQA Diamond Slices (`a4-dflash` `v0` vs `nl4-precision`)

Sampling: `reasoning_effort=medium`, `thinking_budget=4096`, `max_tokens=6144`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `seed=42+idx` on deterministic slice `0..29`:

| Paired Slice | `a4-dflash` (`v0`) | `nl4-precision` | Paired `(n11, n10, n01, n00)` | Exact McNemar `p` |
|---|---:|---:|---:|---:|
| **IFBench (`30/300` prompt strict & loose)** | **`28/30` (`93.33%`)** `[78.68, 98.15]` (`95.07 tok/s`) | `26/30` (`86.67%`) `[70.32, 94.69]` (`53.73 tok/s`) | `(25, 3, 1, 1)` | `0.6250` |
| **IFBench (`33` instructions)** | `31/33` (`93.94%`) | `29/33` (`87.88%`) | — | — |
| **GPQA Diamond (`30/198` slice)** | `22/30` (`73.33%`) `[55.55, 85.82]` (`95.44 tok/s`) | `22/30` (`73.33%`) `[55.55, 85.82]` (`54.55 tok/s`) | `(18, 4, 4, 4)` | `1.0000` |

*Full-dataset `--resume` extension commands:*

```bash
python3 eval/scripts/run_ifbench.py --ifbench-dir "$IFBENCH_DIR" --port <PORT> --out <OUT_DIR> --max-tokens 6144 --thinking-budget 4096 --resume
python3 eval/scripts/run_gpqa_diamond.py --port <PORT> --out <OUT_DIR> --max-tokens 6144 --thinking-budget 4096 --resume
```

---

## 6. Reproducing Evaluations

See [`eval/README.md`](../eval/README.md) for all flags:

```bash
# Pure-CPU dry-run + negative controls (no GPU required)
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  ./bin/goss-eval --dry-run --model models/trunks/daisyrose-27b-w4h1024-p1g.goss --trunk w4

# Engine KLD / needles / speed (GPU required; set ROCR_VISIBLE_DEVICES=1 if device 0 is display)
./bin/goss-eval --model models/trunks/daisyrose-27b-w4h1024-p1g.goss \
  --trunk w4 --prefill-a4 all --prefill-pv auto --needles --needle-64k <64K_CSV> --needle-128k <128K_CSV>

# Telemetry logger (0.2 s sysfs polling)
python3 eval/scripts/telemetry.py --out results/telemetry.csv --interval 0.2 -- <command...>
```

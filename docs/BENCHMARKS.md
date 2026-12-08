# Benchmarks & Limitations — RX 6800 decode, prefill, KLD and task scores (`197 W / -75 mV`)

All measurements in this document were executed on a single AMD Radeon RX 6800 (`gfx1030`, `16,185 MiB` usable VRAM) under the reference system's **`197 W` power cap + `-75 mV` undervolt** (`0 BOOTUP_DEFAULT / auto`, `sclk_med = 2320 MHz`, `temp_junc_max <= 91.0 °C`, net `mem_info_gtt_used` delta = `0 B`, `0.2 s` sysfs telemetry via [`eval/scripts/telemetry.py`](../eval/scripts/telemetry.py)). Detailed window logs live in [`BRANCH6_EVAL_AND_CERTIFICATION.md`](BRANCH6_EVAL_AND_CERTIFICATION.md).

---

## 1. Metric Definitions & Statistical Discipline

- **KLD definition and references:** KLD is reported in nats as mean forward Kullback–Leibler divergence $D_{\mathrm{KL}}(P_{\mathrm{ref}} \| P_{\mathrm{model}})$ over scored tokens. The **2K KLD** rows compare against exact **BF16 teacher** logits; the **64K matched-tail KLD** rows compare against dense **`oracle` (`W4A8` + `W8_ROW`)** logits. These two KLD columns use different reference distributions and are not directly interchangeable.
- **Verify throughput vs. accepted decode throughput:** In Section 3 (`--bench-speed`), `N=4` and `N=8` report speculative verification step throughput (`N` candidate tokens verified per step, assuming 100% acceptance). Actual autoregressive generation speed depends on acceptance length $\tau$ and is reported in Section 4 (HTTP decode) and Section 5 (downstream tasks).
- **Mean vs. aggregate throughput:** Downstream tables report both mean per-task `tok/s` and token-weighted aggregate throughput (`sum(completion_tokens) / sum(decode_s)` and wall-clock `sum(completion_tokens) / sum(wall_s)`).
- **Noise floor & pairing:** On our RX 6800 testbed, single-run throughput differences below `~3%` fall within run-to-run variance unless measured in a same-lease ABBA pair. Downstream A/B comparisons report Wilson 95% confidence intervals and exact two-sided McNemar `p` values ([`eval/scripts/eval_stats.py`](../eval/scripts/eval_stats.py)).
- **Negative controls & quarantine:** `goss-eval --neg-ctrl` verifies zero-logit failure and 1-token prefix sensitivity; `goss-bench-eval --self-check` verified batched-vs-sequential HellaSwag parity (`delta = 0.000000e+00`); quarantined rulers (`json_real_2k`, `needle_128k` KLD, `math_cot_2k`, `code24`, `corpus_64k_v1`) are rejected at runtime.

---

## 2. Quantization & Long-Context Fidelity (`bin/goss-eval`)

### 2K 3-Domain BF16-Teacher KLD & PPL (`code_2k`, `prose_2k`, `math_real_2k`)

| Build | Pack / Attention / Head | `code_2k` KLD / PPL | `prose_2k` KLD / PPL | `math_real_2k` KLD / PPL | 3-Domain Mean KLD | Mean PPL |
|---|---|---:|---:|---:|---:|---:|
| **`nl4-precision`** | `NL4` GPTQ + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.020585` / `4.6845` | `0.128837` / `1.3470` | `0.012149` / `2.0463` | **`0.053857`** | **`2.6926`** |
| **`oracle`** | `W4` + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.026620` / `4.8243` | `0.177887` / `1.4171` | `0.024962` / `2.0409` | `0.076490` | `2.7608` |
| `v0.5 + W8_ROW` *(control)* | `v0.5` GPTQ `W4` + `W4A4` `PV3` + `W8_ROW` | — | — | — | `0.079500` | `2.7775` |
| **`a4-dflash`** *(GPTQ pack)* | `v0.5` GPTQ `W4` + `W4_H1024` + `W4A4` `PV3` | `0.035163` / — | `0.179359` / — | `0.033050` / — | **`0.082524`** | `2.7899` |
| **`vnext`** *(GPTQ pack)* | `v0.5` GPTQ `W4` + `W4_H1024` + MLA + `W8 o` | — | `0.273474` / — | — | `0.143432` | — |
| `a4-dflash` *(earlier RTN pack)* | RTN `W4` + `W4_H1024` + `W4A4` `PV3` | — | — | — | `0.147790` | — |
| **`mallard`** *(cross-base)* | `Obit-Mallard` `W4_H1024` + MLA + `W8 o` | `0.076879` / `4.7499` | `0.337197` / `1.6236` | `0.057800` / `2.0690` | `0.157292` | `2.8142` |

*Notes:*
1. Replacing the earlier RTN `W4` trunk with the `v0.5` GPTQ + `W4_H1024` trunk (`daisyrose-27b-w4h1024-p1g.goss`, SHA-256 `21a14dbd...`) cut `a4-dflash` 2K mean KLD by **`-44.2%`** (`0.147790 -> 0.082524`) and `vnext` 2K mean KLD by **`-25.1%`** (`0.191464 -> 0.143432`).
2. `mallard` is built from `Obit-Mallard-1.0-27B`, so its KLD vs. `DaisyRose-27B` BF16 logits measures cross-model divergence rather than quantization error alone.

### 64K Matched-Tail KLD & 64K / 128K Cloze Needles

Corpus: `corpus_ext_131k` (`--tranche 65536 --match-tail 128000 --score-len 512`, reference: `oracle` dense).

| Build & Pack | `active` / `sparse` | 64K KLD | `P95` / `Top1` | 64K PPL | 64K Prefill (`H2D`) | `64K` Needles | `128K` Needles (`H2D`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** *(dense ref)* | `dense` (`pool=81920`) | `0.000000` (ref) | `0.0000` / `512/512` | `2.0612` | `402.5 tok/s` (`0.00 GiB`) | `5/5` | — |
| **`nl4-precision`** *(NL4 GPTQ)* | `16384` / `16384` | **`0.017531`** | `0.0784` / `483/512` | **`2.0407`** | `430.6 tok/s` (`0.00 GiB`) | `5/5` | `5/5` (`1.284 GiB`) |
| `v0.5 + W8_ROW` *(control)* | `16384` / `16384` | `0.023639` | — / `486/512` | — | — | `5/5` | `5/5` |
| **`a4-dflash`** *(GPTQ pack, `a=16K`)* | `16384` / `16384` | **`0.026774`** | `0.0904` / `484/512` | — | **`859.6 tok/s`** (`0.00 GiB`) | `5/5` | `5/5` |
| `a4-dflash` *(RTN pack, `a=8K`)* | `8192` / `16384` | `0.047463` | `0.2077` / `475/512` | `2.0800` | `858.5 tok/s` (`0.00 GiB`) | `5/5` | `5/5` (`0.622 GiB`) |
| **`vnext`** *(GPTQ pack)* | `MLA idx_i8=1 blk=8` | `0.069452` | — / `467/512` | — | `609.0 tok/s` (`0.00 GiB`) | `5/5` | `5/5` (**`0.000 GiB`**) |
| **`mallard`** *(cross-base)* | `MLA active=4096` | `0.065688` | `0.3025` / `467/512` | `2.0765` | `338.8 tok/s` (`0.00 GiB`) | `5/5` | `5/5` (**`0.000 GiB`**) |

- **Retrieval-validated context vs. maximum operational context:** `vnext` is retrieval-validated through **`128K`** (`594.1 tok/s` prefill at `126,221` tokens, `0.00 GiB` H2D, `5/5` 128K needles, `1,688 MiB` free VRAM). At **`262K` (`CTX=262144`, `POOL=16384`)**, `vnext` has passed VRAM allocation and multi-turn HTTP operation (`358 MiB` free VRAM, `0 GiB` H2D), but retrieval and KLD quality have not yet been measured at `262K`.

---

## 3. Raw Engine Prefill & Verify-Step Matrix (`bin/goss-eval --bench-speed`)

Measured with `--steps 16`, `0` host paging misses (`corpus_ext_131k`). Note: `N=4` and `N=8` measure verification-step throughput (`N` tokens per verify call), not accepted generation speed.

| Build & Pack | `4K` Prefill | `16K` Prefill | `64K` Prefill | `4K` `N=1 / 4 / 8` | `16K` `N=1 / 4 / 8` | `64K` `N=1 / 4 / 8` |
|---|---:|---:|---:|---:|---:|---:|
| **`a4-dflash`** *(RTN matrix, `a=16K`)* | `1279.0` | `1033.4` | `857.7` | `30.11 / 113.12 / 198.72` | `27.97 / 96.87 / 150.22` | `27.85 / 95.55 / 147.41` |
| **`a4-dflash`** *(RTN matrix, `a=8K`)* | `1279.5` | `1033.5` | `857.5` | `30.08 / 113.10 / 198.65` | `29.24 / 106.92 / 175.83` | `29.09 / 105.48 / 172.73` |
| **`vnext`** *(RTN matrix)* | `808.5` | `645.7` | `604.3` | `25.77 / 91.18 / 153.61` | `25.42 / 89.93 / 151.66` | `25.20 / 89.07 / 149.67` |
| **`mallard`** *(Obit-Mallard)* | `735.6` | `420.1` | `338.2` | `24.73 / 86.53 / 143.20` | `24.28 / 84.12 / 138.53` | `23.31 / 78.58 / 125.95` |
| **`oracle`** | `767.3` | `648.1` | `555.5` | `27.57 / 104.74 / 186.44` | `25.85 / 91.29 / 146.01` | `25.85 / 90.16 / 143.11` |
| **`nl4-precision`** *(NL4 GPTQ)* | `543.5` | `481.7` | `430.3` | `26.79 / 100.18 / 175.96` | `25.24 / 87.80 / 139.03` | `25.17 / 86.96 / 136.72` |

*GPTQ pack spot check (`a4-dflash`, `a=16K`): `859.6 tok/s` `64K` prefill, `147.6 tok/s` `N=8` @ `64K` (comparable throughput on the measured workloads).*

---

## 4. Live HTTP Server Throughput, Parity & CPU Sampler (`bin/goss-server`)

All 7 presets passed `/health`, `tests/http/goss2_stage4_http.py --short`, and round-0 == round-1 greedy SHA-256 determinism (`NO_SHA256=1`, `197 W / -75 mV`). `a4-dflash == a4-mtp == minimal` produced 3/3 bit-exact greedy SHA-256 parity across `code` (`812` tok), `prose` (`996` tok), and `d32k` (`39,458` tok).

| Preset & Pack | `ctx` / `pool` / `active` | `spec_mode` (`max_draft`) | Free VRAM | `code` PF / Dec (`tau`) | `prose` PF / Dec (`tau`) | `d32k` PF / Dec (`tau`) |
|---|---|---|---:|---|---|---|
| **`a4-dflash`** *(GPTQ pack)* | `163840` / `65536` / `16384` | `dflash2+sam` (`7`) | `464.0 MiB` | `800.9` / **`90.53`** (`3.606`) | `887.4` / **`89.88`** (`3.606`) | `868.7` / **`75.85`** (`3.710`) |
| **`a4-mtp`** *(RTN pack)* | `163840` / `90112` / `16384` | `mtp+sam` (`7`) | `400.0 MiB` | `841.4` / `63.28` (`2.349`) | `911.3` / `62.94` (`2.327`) | `867.0` / **`80.27`** (`3.657`) |
| **`mallard`** *(Obit-Mallard)* | `131072` / `40960` / `4096` | `dflash2+sam` (`7`) | `750.0 MiB` | `707.8` / `73.36` (`3.368`) | `738.3` / `68.23` (`3.122`) | `365.8` / `72.02` (`4.129`) |
| **`vnext`** *(GPTQ pack)* | `131072` / `40960` / `16384` | `mall-dmtp+mtp+sam` (`3`) | `1688.0 MiB` | `—` / `45.27` | `—` / `44.46` | `—` / `46.42` |
| **`oracle`** | `163840` / `81920` / `16384` | `none` (`7`) | `488.0 MiB` | `612.3` / `28.01` (`1.000`) | `650.4` / `27.98` (`1.000`) | `562.3` / `25.81` (`1.000`) |
| **`nl4-precision`** *(NL4 GPTQ)* | `163840` / `73728` / `16384` | `mtp+sam` (`7`) | `496.0 MiB` | `478.5` / `55.90` (`2.393`) | `501.0` / `56.02` (`2.415`) | `434.7` / `59.20` (`3.012`) |
| `nl4-precision + DFlash2` *(opt-in)* | `163840` / `53248` / `16384` | `dflash2+sam` (`7`) | `424.0 MiB` | — / `70.00` (`3.122`) | — / `79.50` (`3.556`) | — / `69.22` (`3.821`) |
| **`minimal`** *(RTN pack)* | `163840` / `94208` / `16384` | `sam` (`7`) | `500.0 MiB` | `826.4` / `35.57` (`1.185`) | `897.9` / `35.16` (`1.169`) | `864.1` / `48.31` (`1.869`) |

*Additional HTTP & CPU fast-path highlights:*
- **OpenAI API contract & stochastic sampling (`tests/http/test_api_contract.py`):** PASS on `a4-dflash` (`Q-5`: `161.0 tok/s`, `pure top-p`: `104.7 tok/s`), `vnext` (`43.8` / `43.6 tok/s`), and `nl4-precision` (`65.7` / `66.9 tok/s`).
- **`GossSampler` CPU microbenchmark (`[8, 135400]` real logits):** `6.76x` (`2.060 -> 0.305 ms`) on `Q-5` and `26.92x` (`9.545 -> 0.355 ms`) on `pure top-p`, with `0` ID diffs and `max_dp = 0.00e+00`.
- **`vnext` `262K` operational HTTP check:** `CTX=262144 POOL=16384`, `358.0 MiB` free VRAM, `cached=96` multi-turn reuse (`55.39 tok/s`), `goss2_stage4_http.py --short` PASS (operational test only; retrieval/KLD not yet run at `262K`).

---

## 5. Downstream Quality & Agentic Benchmarks

### Paired HellaSwag (`bin/goss-bench-eval`, `N = 500` tasks / `2,000` cases)

`--self-check` (`a4-dflash` `t00000e0`): `batched=3.93793459` vs `seq=3.93793459` (`delta = 0.000000e+00`).

| Arm & Pack | Correct / Total | Accuracy | Wilson 95% CI | Notes |
|---|---:|---:|---:|---|
| **`nl4-precision`** *(NL4 GPTQ)* | `356 / 500` | **`71.20%`** | `[67.08, 75.00]` | Highest accuracy; `p = 0.1338` vs `a4-dflash` GPTQ |
| `v0.5 + W8_ROW` *(control)* | `351 / 500` | `70.20%` | `[66.05, 74.04]` | `p = 0.3593` vs `nl4-precision` |
| `vnext` *(RTN pack)* | `349 / 500` | `69.80%` | `[65.64, 73.66]` | — |
| **`a4-dflash`** *(GPTQ pack)* | `348 / 500` | `69.60%` | `[65.43, 73.47]` | `p = 1.0000` vs earlier RTN pack (`347/500 = 69.40%`) |

### Full HumanEval (`164/164`) — Measured on Earlier RTN 4-Bit Pack

*Note: HumanEval has not yet been rerun on the GPTQ `v0.5 + W4_H1024` flagship pack. Comparable throughput was demonstrated on the measured workloads in Sections 3 and 4, not yet on HumanEval.*

- **HumanEval (`164` tasks, `a4-dflash` RTN pack, `reasoning_effort=medium`, `thinking_budget=4096`, `max_tokens=6144`, `temperature=0.0`):**
  - **`161 / 164` (`98.17%`, Wilson 95% CI `[94.76%, 99.38%]`)**
  - Throughput: `137.53 tok/s` mean per-task decode (`137.08` median), **`131.79 tok/s` aggregate decode**, **`121.12 tok/s` aggregate wall-clock** (`118,848` completion tokens over `983.54 s` wall; `-13.6%` faster wall-clock than `1,137.76 s` at `215 W / 0 mV`)
  - `mean_spec_tau = 5.647`, `7,571` SAM hits, `0` budget/length truncations

### Paired 30-Item IFBench & GPQA Diamond Slices (`a4-dflash` RTN Pack vs. `nl4-precision`)

Sampling: `reasoning_effort=medium`, `thinking_budget=4096`, `max_tokens=6144`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `seed=42+idx` on deterministic slice `0..29` (`fingertap/GPQA-Diamond` derivative for GPQA):

| Paired Slice | `a4-dflash` *(RTN pack)* | `nl4-precision` *(NL4 GPTQ)* | Paired `(n11, n10, n01, n00)` | Exact McNemar `p` |
|---|---:|---:|---:|---:|
| **IFBench (`30/300` prompt strict & loose)** | **`28/30` (`93.33%`)** `[78.68, 98.15]` | `26/30` (`86.67%`) `[70.32, 94.69]` | `(25, 3, 1, 1)` | `0.6250` |
| *IFBench throughput (mean / agg decode / agg wall)* | `95.07 / 95.60 / 94.15 tok/s` | `53.73 / 54.26 / 53.75 tok/s` | — | — |
| **IFBench (`33` instructions)** | `31/33` (`93.94%`) | `29/33` (`87.88%`) | — | — |
| **GPQA Diamond (`30/198` slice)** | `22/30` (`73.33%`) `[55.55, 85.82]` | `22/30` (`73.33%`) `[55.55, 85.82]` | `(18, 4, 4, 4)` | `1.0000` |
| *GPQA throughput (mean / agg decode / agg wall)* | `95.44 / 88.91 / 87.63 tok/s` | `54.55 / 53.32 / 52.72 tok/s` | — | — |

*(GPQA extraction tier breakdown on those historical runs: `a4-dflash` `25/30` explicit `Answer:`, `2/30` tail fallback, `3/30` none; `nl4-precision` `28/30` `Answer:`, `0/30` fallback, `2/30` none.)*

### Quality Preservation and Limitations

| Benchmark / Metric | `a4-dflash` (RTN W4) | `nl4-precision` (NL4 GPTQ) |
|---|---:|---:|
| 2K mean KLD vs BF16 (lower is better) | `0.147790` | `0.053857` |
| IFBench (`30`-item slice) | `28/30` (`93.33%`) | `26/30` (`86.67%`) |
| GPQA Diamond (`30`-item slice) | `22/30` (`73.33%`) | `22/30` (`73.33%`) |
| Mean IFBench throughput | `95.07 tok/s` | `53.73 tok/s` |
| Mean GPQA throughput | `95.44 tok/s` | `54.55 tok/s` |

1. **Numerical fidelity does not guarantee downstream task gains:** `nl4-precision` cuts 2K KLD by `63.6%` relative to the RTN W4 pack, yet did not score higher on these 30-item IFBench and GPQA slices.
2. **Paired 30-item slices do not prove equivalence:** Wide confidence intervals and McNemar `p = 0.625` / `1.000` show these slices are too small to rule out meaningful task differences.
3. **30-item subsets are not full benchmarks:** Deterministic `0..29` slices do not substitute for full `300`-prompt IFBench or `198`-question GPQA Diamond runs.
4. **Upstream comparisons require matched protocols:** Comparing against official `DaisyRose-27B` numbers requires matching the reference evaluation's thinking budget, max-token limit, and sampling protocol. Goss's `4096`-token thinking budget and `6144`-token `max_tokens` limit were chosen for our evaluation runs and may differ from RadixArk's evaluation setup.
5. **GPTQ flagship pack pending downstream reruns:** HumanEval, IFBench, and GPQA Diamond have not yet been rerun on the promoted `v0.5 + W4_H1024` GPTQ pack (`a4-dflash` GPTQ is currently certified on 2K/64K KLD, 64K/128K needles, HellaSwag `N=500`, and live HTTP throughput/parity).

*Full-dataset `--resume` extension commands (note: `run_humaneval.py` requires `--allow-unsafe-code-exec` inside an isolated container/VM):*

```bash
python3 eval/scripts/run_ifbench.py --ifbench-dir "$IFBENCH_DIR" --port <PORT> --out <OUT_DIR> --max-tokens 6144 --thinking-budget 4096 --resume
python3 eval/scripts/run_gpqa_diamond.py --port <PORT> --out <OUT_DIR> --max-tokens 6144 --thinking-budget 4096 --resume
```

---

## 6. Reproducing Evaluations

See [`eval/README.md`](../eval/README.md) for all flags:

```bash
# GPU-free dry-run + negative controls (no GPU required)
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  ./bin/goss-eval --dry-run --model models/trunks/daisyrose-27b-w4h1024-p1g.goss --trunk w4

# Engine KLD / needles / speed (GPU required)
./bin/goss-eval --model models/trunks/daisyrose-27b-w4h1024-p1g.goss \
  --trunk w4 --prefill-a4 all --prefill-pv auto --needles --needle-64k <64K_CSV> --needle-128k <128K_CSV>

# Telemetry logger (0.2 s sysfs polling)
python3 eval/scripts/telemetry.py --out results/telemetry.csv --interval 0.2 -- <command...>
```

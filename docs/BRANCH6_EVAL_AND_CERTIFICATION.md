# Branch 6 Unified Evaluation Suite & Single-Envelope Certification (`branch/eval-suite-and-certification`)

Unified evaluation harness consolidation ([`eval/`](../eval/README.md)) and full-roster certification of all 7 release builds on AMD Radeon RX 6800 (`gfx1030`) under the single standing **`197 W / -75 mV`** (`0 BOOTUP_DEFAULT / auto`) power envelope.

---

## 1. Unified Suite & Pure-CPU Gate

- **Build-Graph C++/HIP Binaries (`Makefile` `eval` target):**
  - [`bin/goss-eval`](../eval/src/goss_eval.cpp): `--dry-run`, `--kld-2k` (`--neg-ctrl`), `--longctx-kld` (matched-tail), `--needles` (`--neg-ctrl`), `--bench-speed`, strict `--trunk auto|w4|nl4` enforcement via `probe_goss_file_info`, and retired-ruler quarantine rejection.
  - [`bin/goss-bench-eval`](../eval/src/goss_bench_eval.cpp): pure-CPU `--build-hellaswag` (`GossTokenizer` P1G-EU BPE) and batched-vs-sequential `--self-check` HellaSwag scorer.
- **Self-Contained Python Harnesses ([`eval/scripts/`](../eval/scripts/)):**
  - `telemetry.py` (`0.2 s` hwmon/sysfs sampler), `eval_stats.py` (Wilson 95% CI, exact two-sided McNemar, paired bootstrap CI, strict `require_key`, retired-ruler quarantine guard), `run_hellaswag.py`, `run_http_throughput.py`, `run_humaneval.py`, `run_ifbench.py`, and `run_gpqa_diamond.py`.
- **Pure-CPU Gate (`ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=`):**
  - `make all -j$(nproc)`: **`185/185` HSACO kernels `SCR=0, VSpill=0, SSpill=0`**, `goss2-stage0-test` + `-san` (`11,533/11,533`), `goss-container-test` (`66/66`), `goss-digest-test` (`14/14`), `goss-request-test` (`186/186`), `goss-tools-test` (`42/42`), `goss-stream-test` (`34/34`), `goss-penalty-test` (`35/35`), `goss-sampler-test` + `-san` (`28/28`), `goss-ledger-cli`, `test_packers.py` (`32/32`), and [`test_eval_suite.py`](../tests/cpu/test_eval_suite.py) — **ALL PASS**.
  - `--check-only`: HumanEval (`164/164` canonical pass + failure/extractor fixtures), GPQA Diamond (`198/198` + 8 fixtures), and IFBench (`300/300`, SHA-256 `6fdd5e78...` + official verifier fixtures) — **ALL PASS**.

---

## 2. Single-Envelope Telemetry & Hygiene (`197 W / -75 mV`)

All GPU runs executed inside an isolated GPU measurement session (`ROCR_VISIBLE_DEVICES=1`), `0.2 s` sysfs polling via `eval/scripts/telemetry.py`:

| Window | Scope | Samples | `power_cap` | `sclk` med / max | `power` med / max | `temp_junc` max | Post-window `gtt_delta` / `lent` |
|---|---|---:|---:|---:|---:|---:|---|
| **Win 1** | `bin/goss-eval` (5 builds: KLD, needles, speed) | `21,174` | `197.0 W` | `2320 / 2320 MHz` | `196.0 / 199.0 W` | `91.0 °C` | `0 B` post-teardown (`19,849,216 B`, `vram=16.48 MiB`), `lent: no` |
| **Win 2** | `bin/goss-bench-eval` HellaSwag (`N=500`, 3 arms) | `5,785` | `197.0 W` | `2320 / 2320 MHz` | `164.0 / 199.0 W` | `89.0 °C` | `0 B` (`19,849,216 B`, `vram=16.48 MiB`), `lent: no` |
| **Win 3** | All 7 presets HTTP contract + throughput + parity | `6,616` | `197.0 W` | `2320 / 2320 MHz` | `195.0 / 199.0 W` | `90.0 °C` | `0 B` (`19,849,216 B`, `vram=16.48 MiB`), `lent: no` |
| **Win 4a** | `a4-dflash` HumanEval 164 + IFBench 30 + GPQA 30 | `18,127` | `197.0 W` | `2320 / 2320 MHz` | `191.0 / 199.0 W` | `91.0 °C` | `0 B` (`19,849,216 B`, `vram=16.48 MiB`) |
| **Win 4b** | `nl4-precision` paired IFBench 30 + GPQA 30 | `15,730` | `197.0 W` | `2320 / 2320 MHz` | `169.0 / 193.0 W` | `90.0 °C` | `0 B` (`19,849,216 B`, `vram=16.48 MiB`), `lent: no` |

*(Note: Win 1 stopped `telemetry.py` immediately before `sleep 1` teardown, sampling a transient `20,480 B` GTT delta mid-cleanup; immediate post-window sysfs read confirmed `mem_info_gtt_used = 19,849,216 B`, `mem_info_vram_used = 17,276,928 B`, `GPU free 16,351 MiB`, and `0` `dmesg` GPU errors.)*

---

## 3. Window 1: Unified Engine Quality, Needles & Speed (`bin/goss-eval`)

### Negative Controls
- `goss-eval --neg-ctrl` on `a4-dflash`: zero-logit KLD check PASS, 1-token prefix mutation logit shift PASS, zero-logit needle check (`0/5`) PASS.
- `goss-eval --dry-run` rejects mismatched `--trunk` and quarantined rulers (`json_real_2k`, `needle_128k_kld`, `math_cot_2k`, `code24`, `corpus_64k_v1`).

### 2K 3-Domain BF16-Teacher KLD / PPL (`code_2k`, `prose_2k`, `math_real_2k`)
Precision monotonicity gate (`nl4-precision < oracle < a4-dflash`): **PASS**.

| Build | Trunk / Attention / Head | `code_2k` KLD / PPL | `prose_2k` KLD / PPL | `math_real_2k` KLD / PPL | 3-Domain Mean KLD | Mean PPL |
|---|---|---:|---:|---:|---:|---:|
| **`nl4-precision`** | `NL4 v2` + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.020585` / `4.6845` | `0.128837` / `1.3470` | `0.012149` / `2.0463` | **`0.053857`** | **`2.6926`** |
| **`oracle`** | `W4` + `W8 kvo` + `W4A8` `PV1` + `W8_ROW` | `0.026620` / `4.8243` | `0.177887` / `1.4171` | `0.024962` / `2.0409` | `0.076490` | `2.7608` |
| **`a4-dflash`** | `W4_H1024` + `W4A4` `PV3` | `0.072009` / `4.7280` | `0.322759` / `1.5767` | `0.048603` / `2.0786` | `0.147790` | `2.7945` |
| **`vnext`** | `W4_H1024` + `vnext-mla` (`idx_int8=1, blk=8`) + `W8o` + `PV3` | `0.101170` / `4.8470` | `0.400862` / `1.7025` | `0.072361` / `2.1153` | `0.191464` | `2.8883` |
| **`mallard`** *(note)* | `Obit-Mallard` `W4_H1024` + `w8mla` + `W8o` + `PV3` | `0.076879` / `4.7499` | `0.337197` / `1.6236` | `0.057800` / `2.0690` | `0.157292` | `2.8142` |

*(Note: `mallard` is trained from the distinct `Obit-Mallard-1.0-27B` checkpoint, so its KLD against DaisyRose-27B BF16 teacher logits is a cross-model reference rather than a quantization-loss delta.)*

### 64K Matched-Tail KLD/PPL (`corpus_ext_131k`, `--tranche 65536 --match-tail 128000 --score-len 512`) & 64K/128K Needles
Gate (`a4-dflash` 64K KLD `<= 0.050`, all builds `5/5` 64K + `5/5` 128K needles): **PASS**.

| Build | `active` / `sparse` | 64K KLD (vs `oracle` dense) | 64K `P95` / `Top1` | 64K PPL | 64K Prefill (`H2D`) | `64K` Needles | `128K` Needles (`H2D`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`oracle` (dense ref)** | `dense` (`pool=81920`) | `0.000000` (ref) | `0.0000` / `512/512` | `2.0612` | `402.5 tok/s` (`0.00 GiB`) | **`5/5`** | — |
| **`nl4-precision`** | `16384` / `16384` | **`0.017531`** | `0.0784` / `483/512` | **`2.0407`** | `430.6 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (`1.284 GiB`) |
| **`a4-dflash` (`a=16K`)** | `16384` / `16384` | **`0.040953`** | `0.1781` / `477/512` | `2.0942` | **`858.6 tok/s`** (`0.00 GiB`) | **`5/5`** | **`5/5`** (`0.622 GiB`) |
| **`a4-dflash` (`a=8K`)** | `8192` / `16384` | **`0.047463`** | `0.2077` / `475/512` | `2.0800` | **`858.5 tok/s`** (`0.00 GiB`) | **`5/5`** | **`5/5`** (`0.622 GiB`) |
| **`vnext`** | `MLA idx_i8=1 blk=8` | `0.078573` | `0.3661` / `460/512` | `2.1112` | `605.4 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (**`0.000 GiB`**) |
| **`mallard`** *(cross-base)* | `MLA active=4096` | `0.065688` | `0.3025` / `467/512` | `2.0765` | `338.8 tok/s` (`0.00 GiB`) | **`5/5`** | **`5/5`** (**`0.000 GiB`**) |

### Prefill & Raw Decode Matrix (`197 W / -75 mV`, `--steps 16`, `0` misses)

| Build | `4K` Prefill | `16K` Prefill | `64K` Prefill | `4K` `N=1/4/8` (`tok/s`) | `16K` `N=1/4/8` (`tok/s`) | `64K` `N=1/4/8` (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **`a4-dflash` (`a=16K`)** | `1279.0` | `1033.4` | **`857.7`** | `30.11 / 113.12 / 198.72` | `27.97 / 96.87 / 150.22` | `27.85 / 95.55 / 147.41` |
| **`a4-dflash` (`a=8K`)** | `1279.5` | `1033.5` | **`857.5`** | `30.08 / 113.10 / 198.65` | `29.24 / 106.92 / 175.83` | `29.09 / 105.48 / 172.73` |
| **`vnext`** | `808.5` | `645.7` | `604.3` | `25.77 / 91.18 / 153.61` | `25.42 / 89.93 / 151.66` | `25.20 / 89.07 / 149.67` |
| **`mallard`** | `735.6` | `420.1` | `338.2` | `24.73 / 86.53 / 143.20` | `24.28 / 84.12 / 138.53` | `23.31 / 78.58 / 125.95` |
| **`oracle`** | `767.3` | `648.1` | `555.5` | `27.57 / 104.74 / 186.44` | `25.85 / 91.29 / 146.01` | `25.85 / 90.16 / 143.11` |
| **`nl4-precision`** | `543.5` | `481.7` | `430.3` | `26.79 / 100.18 / 175.96` | `25.24 / 87.80 / 139.03` | `25.17 / 86.96 / 136.72` |

---

## 4. Window 2: Paired HellaSwag (`bin/goss-bench-eval`, `N=500` tasks / `2,000` cases)

- **`--self-check` (`a4-dflash` `t00000e0`):** `batched=3.93793459` vs `seq=3.93793459`, **`delta=0.000000e+00 < 1e-3`** (PASS).

| Arm | Correct / Total | Accuracy | Wilson 95% CI | Paired Delta vs `a4-dflash` | Discordant (`n10`, `n01`) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| **`a4-dflash`** | `347 / 500` | `69.40%` | `[65.23, 73.28]` | — | — | — |
| **`nl4-precision`** | `356 / 500` | **`71.20%`** | `[67.08, 75.00]` | `+1.80 pp` | `(9, 18)` | `0.1221` |
| **`vnext`** | `349 / 500` | `69.80%` | `[65.64, 73.66]` | `+0.40 pp` | `(13, 15)` | `0.8506` |

---

## 5. Window 3: All 7 Release Presets Live HTTP Contract, Throughput & Parity

All 7 presets launched cleanly via `./presets/launch.sh <preset>` (`NO_SHA256=1`, `197 W / -75 mV`):
- **`goss2_stage4_http.py --short`:** **7/7 PASS** (`--expect-draft` on 6 drafted builds, omitted on `oracle`).
- **`test_api_contract.py`:** **PASS** on `a4-dflash` (`Q-5` `161.0 tok/s`, `pure top-p` `104.7 tok/s`), `vnext` (`43.8` / `43.6 tok/s`), and `nl4-precision` (`65.7` / `66.9 tok/s`).
- **Same-Trunk Greedy SHA-256 Parity (`a4-dflash == a4-mtp == minimal`):** **3/3 prompts bit-exact** (`code: e75f54c603cbb01f`, `prose: 5e77765e95f3bd23`, `d32k: 58a5f3711dad8b48`); round-0 == round-1 on all 7 presets.

| Preset | `ctx` / `pool` / `active` | `spec_mode` (`max_draft`) | Free VRAM | `code` (`812` tok) PF / Dec (`tau`) | `prose` (`996` tok) PF / Dec (`tau`) | `d32k` (`39,458` tok) PF / Dec (`tau`) |
|---|---|---|---:|---|---|---|
| **`a4-dflash`** | `163840` / `65536` / `16384` | `dflash2+sam` (`7`) | `464.0 MiB` | `845.0` / **`89.37`** (`3.606`) | `890.8` / **`85.01`** (`3.413`) | `866.9` / **`83.13`** (`4.129`) |
| **`a4-mtp`** | `163840` / `90112` / `16384` | `mtp+sam` (`7`) | `400.0 MiB` | `841.4` / `63.28` (`2.349`) | `911.3` / `62.94` (`2.327`) | `867.0` / `80.27` (`3.657`) |
| **`mallard`** | `131072` / `40960` / `4096` | `dflash2+sam` (`7`) | `750.0 MiB` | `707.8` / `73.36` (`3.368`) | `738.3` / `68.23` (`3.122`) | `365.8` / `72.02` (`4.129`) |
| **`vnext`** | `131072` / `40960` / `16384` | `mall-dmtp+mtp+sam` (`3`) | `1688.0 MiB` | `742.2` / `43.25` (`1.842`) | `772.8` / `40.91` (`1.766`) | `613.1` / `52.37` (`2.485`) |
| **`oracle`** | `163840` / `81920` / `16384` | `none` (`7`) | `488.0 MiB` | `612.3` / `28.01` (`1.000`) | `650.4` / `27.98` (`1.000`) | `562.3` / `25.81` (`1.000`) |
| **`nl4-precision`** | `163840` / `73728` / `16384` | `mtp+sam` (`7`) | `496.0 MiB` | `478.5` / `55.90` (`2.393`) | `501.0` / `56.02` (`2.415`) | `434.7` / `59.20` (`3.012`) |
| **`minimal`** | `163840` / `94208` / `16384` | `sam` (`7`) | `500.0 MiB` | `826.4` / `35.57` (`1.185`) | `897.9` / `35.16` (`1.169`) | `864.1` / `48.31` (`1.869`) |

---

## 6. Window 4: Flagship Quality & Agentic Certification (`197 W / -75 mV`)

### Full HumanEval (`164/164`) — `a4-dflash` (RTN pack)
- **Conditions:** `REASONING_EFFORT=medium`, `THINKING_BUDGET=4096`, `DEFAULT_MAX_TOKENS=6144`, `temperature=0.0`, `--timeout 300`.
- **Pack:** the earlier RTN `W4_G256` + `W4_H1024` trunk (`daisyrose-27b-v0-w4head-h1024.goss`, `.goss` v1). HumanEval has **not** been rerun on the promoted GPTQ `v0.5` trunk (`daisyrose-27b-w4h1024-p1g.goss`, `21a14dbd...`); the two are different artifacts rather than one artifact in two containers — see the [provenance audit](https://github.com/AgentAtelier/goss-research/blob/main/AUDIT_ARTIFACT_PROVENANCE_20261208.md).
- **Result:** **`161/164` (`98.17%`, Wilson 95% CI `[94.76%, 99.38%]`)** — identical failure set (`HumanEval/38, /50, /145`) to Dec 4 baseline, **`mean_decode_tok_s = 137.53`** (`median 137.08`), `mean_spec_tau = 5.647`, `7,571` SAM hits, `0` budget hits, `0` `length` truncations, **`983.54 s`** wall (`-13.6%` faster than Dec 4 `1,137.76 s` at `215 W / 0 mV`). **Gate (`>= 160/164`): PASS.**

### Paired IFBench (`30/300` Slice) & GPQA Diamond (`30/198` Slice) — `a4-dflash` vs `nl4-precision`
- **Conditions:** `REASONING_EFFORT=medium`, `THINKING_BUDGET=4096`, `DEFAULT_MAX_TOKENS=6144`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `seed=42+idx`, deterministic indices `0..29`.

| Benchmark (Paired Slice) | `a4-dflash` | `nl4-precision` | Paired `(n11, n10, n01, n00)` | Exact McNemar `p` |
|---|---:|---:|---:|---:|
| **IFBench (`30/300` prompt loose & strict)** | **`28/30 = 93.33%`** `[78.68, 98.15]` (`95.07 tok/s`) | `26/30 = 86.67%` `[70.32, 94.69]` (`53.73 tok/s`) | `(25, 3, 1, 1)` | `0.6250` |
| **IFBench (`33` instructions loose & strict)** | `31/33 = 93.94%` | `29/33 = 87.88%` | — | — |
| **GPQA Diamond (`30/198` slice)** | `22/30 = 73.33%` `[55.55, 85.82]` (`95.44 tok/s`) | `22/30 = 73.33%` `[55.55, 85.82]` (`54.55 tok/s`) | `(18, 4, 4, 4)` | `1.0000` |

*Full-dataset `--resume` commands (extending the exact `results/branch6_cert_20261207/win4/` output directories):*
```bash
# Full IFBench 300/300 (replace <PORT> with live server port and <OUT> with a4_ifbench_30 or nl4_ifbench_30)
python eval/scripts/run_ifbench.py --ifbench-dir "$IFBENCH_DIR" --port <PORT> --out <OUT> --max-tokens 6144 --thinking-budget 4096 --resume
# Full GPQA Diamond 198/198
python eval/scripts/run_gpqa_diamond.py --port <PORT> --out <OUT> --max-tokens 6144 --thinking-budget 4096 --resume
```

---

## 7. Follow-Up Pack Promotion (`v0.5 + W4_H1024` v2) & `nl4-precision + DFlash2` A/B (`results/branch6_cert_20261207/followup_pack_ab/`)

Root-cause investigation showed that `a4-dflash` and `vnext` previously symlinked `models/trunks/daisyrose-27b-w4h1024-p1g.goss` to the uncalibrated `v0` RTN trunk, whereas `daisyrose-27b-w4h1024-w8head-p1g.goss` (`rx6800.goss`) held the `v0.5` GPTQ trunk (`399` trunk weight tensors differing with a `±1/±2` nibble signature, `0` diffs on all `354` non-W4 tensors including `output_norm.weight`). Using the new CPU-only streaming splicer ([`packers/splice_goss_head.py`](../packers/splice_goss_head.py)), we spliced the `v0.5` trunk with the `W4_H1024` head into a `.goss` v2 container (`daisyrose-27b-w4h1024-p1g.goss`, `14,115,283,712 B`, `goss-verify --full-sha256` PASS `21a14dbd...`) and certified it in a single **`197 W / -75 mV`** GPU window (`16,403` telemetry samples, `sclk_med = 2320 MHz`, `power_med = 195.0 W`, `temp_junc_max = 89.0 °C`, `gtt_delta = 0 B`, `lent: no`):

- **`a4-dflash` (`v0.5 + W4_H1024` promoted):**
  - **2K 3-domain KLD:** `0.147790 -> 0.082524` (**`-44.2%`**; `code_2k 0.035163 / prose_2k 0.179359 / math_real_2k 0.033050`, `mean_ppl = 2.7899`).
  - **64K matched-tail KLD & needles:** `0.040953 -> 0.026774` (`P95 = 0.0904`, `Top1 = 484/512`), `5/5` 64K + `5/5` 128K needles PASS, `859.6 tok/s` 64K prefill, `147.6 tok/s` `N=8` @ 64K.
  - **Paired HellaSwag (`N=500`):** `348/500 = 69.60%` (`[65.43, 73.47]`, `p = 1.0000` vs `v0`, `p = 0.1338` vs `nl4-precision`).
  - **Live HTTP (`pool=65536`, `464.0 MiB` free):** `code 800.9 / 90.53` (`tau=3.606`), `prose 887.4 / 89.88` (`tau=3.606`), `d32k 868.7 / 75.85` (`tau=3.710`); 3/3 bit-exact greedy SHA-256 parity with `minimal` (`v0.5 + W4_H1024`).
- **`v0.5 + W8_ROW` control (`rx6800.goss`):** 2K KLD `0.079500` (`ppl=2.7775`), 64K KLD `0.023639` (`486/512`), `10/10` needles, HellaSwag `351/500 = 70.20%` (`[66.05, 74.04]`, `p = 0.3593` vs `nl4-precision`), live HTTP `pool=57344` (`410.0 MiB` free), `91.73 / 89.72 / 72.31 tok/s` — confirming `W4_H1024` adds only `+0.0030` nats 2K KLD while saving `325.92 MiB` (preserving `pool=65536` on `a4-dflash` and `262K` full-VRAM on `vnext`).
- **`vnext` (`v0.5 + W4_H1024` promoted):** 2K KLD `0.191464 -> 0.143432` (**`-25.1%`**, `prose_2k 0.400862 -> 0.273474`), 64K KLD `0.078573 -> 0.069452` (`467/512`), `10/10` needles (`0.000 GiB` H2D), `609.0 tok/s` 64K prefill, live HTTP `45.27 / 44.46 / 46.42 tok/s` (`1688.0 MiB` free @ 128K; `349.34 MiB` free @ 262K `--dry-run`).
- **`nl4-precision + DFlash2 + SAM` opt-in (`MTP_MODEL="" DMTP_MODEL=models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm ADAPTIVE_DRAFT=1`, `pool=53248`, `424.0 MiB` free):** `70.00 / 79.50 / 69.22 tok/s` (`tau = 3.122 / 3.556 / 3.821`, `+17%..+42%` decode over `mtp+sam`) with 3/3 bit-exact greedy SHA-256 parity vs `win3/nl4-precision`.
- **Component 1 cleanups landed:** `kTdpWatts = 197` + `kTdpSafetyCapWatts = 215` and exact `kTrunkW8HeadBytes` / `kTrunkW4HeadBytes` in [`engine/include/goss2_hw.hpp`](../engine/include/goss2_hw.hpp), neutral ledger label in [`engine/include/goss2_ledger.hpp`](../engine/include/goss2_ledger.hpp), exact constant in [`engine/src/goss2_ledger_cli.cpp`](../engine/src/goss2_ledger_cli.cpp), and multi-bundle `.hip_fatbin` support in [`tools/audit_hsaco.py`](../tools/audit_hsaco.py) (`185/185` PASS on linked `bin/goss-server`).

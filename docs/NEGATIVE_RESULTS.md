# Negative Results & Quarantined Reference Benchmarks (`gfx1030` / DaisyRose-27B)

Enforceable registry of approaches, kernels, quantization schemes, speculation variants, and evaluation benchmarks that were measured, falsified, and closed. Every entry carries its closing evidence, scope, and the explicit condition required to revisit it.

---

## 1. Kernel, ISA & RDNA2 Microarchitecture (`gfx1030`)

| # | Rejected Approach | Evidence | Scope | `Revisit only if:` |
|---|---|---|---|---|
| 1.1 | **`D4-3` `flash6_xn` (`TN=4` cooperative Q-tile decode attention)** | Raises VGPRs `57 -> 103` (halving CU occupancy), cuts grid parallelism `4x` at `N=4`, and regresses `-0.85%..-6.52%` across `N=4` and `-1.45%..-3.64%` at sparse `36K N=8` (`BRANCH4_SPECULATION_AND_VNEXT.md` §3). | `gfx1030` paged `Q8/Q8` decode/verify | A new kernel avoids the `>64` VGPR occupancy cliff and beats stock `flash6` across `N=4` and sparse `36K N=8` |
| 1.2 | **`D4-4` `flash6` `split_k < 32` or `N`-adaptive `split_k`** | Lower `split_k` (`sk8` `-2.14%..-8.61%`) and `adapt_32_8_1d` (`-21.26%..-32.66%` at `N=8`) lose across `8K` & `16K`; `reduce_dyn` costs only `0.022–0.033 ms/L` and fixed `split_k=32` gives `0.0` ULP `N=1<->N=8` invariance. | `flash6` paged `Q8/Q8` decode | Attention dimensions or CU count change (`!= 60` CUs) |
| 1.3 | **`D4-5` `buffer_load` rewrite of `global_load` kernels** | Static ISA audit (`187` WGP / `183` CU kernels) shows `0` `flat_load`, `0` `buffer_load`, `SCR=0`; `global_load` already has independent `vmcnt` tracking on `gfx1030`. | `gfx1030` HIP kernels | A specific kernel demonstrates measurable scalar/address-register savings via `buffer_load` on `gfx1030` |
| 1.4 | **`Track 3 opt96` (`> 8` waves/SIMD occupancy trade)** | Dropping `gqa_flash_prefill` `119 -> 94` VGPRs (`8 -> 10` waves/SIMD) slowed 27K prefill (`0.975x` W4A8, `0.977x` A4) by breaking `fdot2` unrolling (`128 -> 40`). | `gfx1030` Wave32 `q8_q4`/`q8_q8` attention | Measured on a fundamentally different attention inner loop |
| 1.5 | **`Track 4b` AQL micro-fusion (`F1..F6`)** | `F6` already fused, `F5` unused in verify, `F3` grid mismatch, `smalln<8` at `110`-VGPR cliff; all 6 combined cap at `0.69–0.88 ms/step` (`1.5–1.9%`), inside `3%` noise floor. | `goss2` decode verify step | Kernel dispatch latency (`~33 us`) or step shape changes materially |
| 1.6 | **`PR1-3` `-mcumode` on `W4A8` prefill (`kernels_linear`)** | Regressed `W4A8 off` prefill `-22.36%` @ `4K` and `-17.34%` @ `16K` from CU wave starvation; split-TU (`WGP` for `W4A8` GEMM + `topk`, `-mcumode` for `W4A4` GEMM + paged KV + indexer) is strictly superior. | `gfx1030` `W4A8` prefill | A new `W4A8` GEMM tile schedule eliminates CU starvation |
| 1.7 | **`PR2` `cu_swiz` u2 & `swiz_regdb` register double-buffer** | Unroll-2 `cu_swiz` slipped `-0.46%..-0.50%` in `-mcumode`; `swiz_regdb` hit `145` VGPRs (`SCR=20, VSpill=4`, `-27.01%`). `cu_u4sp` (unroll-4 + early `D_wg/D_ag` prefetch) hits `42.04 TMAC/s` (`SCR=0`). | `W4A4` `128x64` GEMM on `gfx1030` | A tile layout cuts accumulator VGPR footprint below `64` |
| 1.8 | **`PR4` `PV2` (naive FP16 `P@V`) & `PV4`/`PV5` tiered `P@V`** | `PV2` suffered `rel_l2 = 1.443e-1` (`504x` worse than `PV3` `f16pv_pscale` `2.859e-4`) on extreme sinks; `PV4`/`PV5` degraded 64K KLD (`0.0309`/`0.0275` vs `PV3` `0.0257`). | `gqa_flash_prefill_paged_q8q8` | Replaced by an exact FP16-compatible rescaling proof |
| 1.9 | **`PR5` FP8 indexer & `-mcumode` `topk_select`** | FP8 `indexer_score` ran `5.71x–10.59x` slower than INT8; `-mcumode` slowed `topk_select` `+4.2%..+23.5%` (`+21.3%` on `128K`). Keep INT8 `-mcumode` indexer + `WGP` `topk_select`. | `gfx1030` Mallard/QSA indexer | Next-gen hardware adds native FP8 `dot` instructions |
| 1.10 | **`PR3` `pp_power_profile_mode = 5 COMPUTE`** | Neutral in warm steady-state (`+0.02%..+0.06%` @ `215 W`, `-0.13%..+0.01%` @ `197 W`) while locking manual DPM. Keep `0 BOOTUP_DEFAULT` (`auto`). | RX 6800 (`0x73bf`) | Driver DPM firmware changes |
| 1.11 | **`Dequant -> FP16` prefill GEMM** | `3.26–6.26 TFLOPS` vs native `sdot4` `20.20` / `rocBLAS INT8` `30.16 TFLOPS`. | `gfx1030` ISA | Never (`gfx1030` hardware property) |
| 1.12 | **ISA `slc`/`glc` MALL pinning, passive cross-token MALL retention, & `hipDeviceMallocUncached`** | Three encodings verified: warm `GDN30` regressed `149.5 -> 198.5 us` (equal to cold) and lost `-14%` streaming; `256 MiB` streaming erases passive retention (`260` probes); `hipDeviceMallocUncached` showed no read win (`~16.80 ms` vs `~140 us`). | `gfx1030` 128 MiB MALL | Verified hardware-level selective MALL PTE control |
| 1.13 | **`hipGraphLaunch` for dispatch bubbles, `60`-WG persistent kernels, & `Dual-ACE < 25 us`** | `hipGraphLaunch` `-1.1%` cold / `-3.2%` warm (`320` ops); `60`-WG persistent `+31.6%` slower (`4` waves/CU starvation); Dual-ACE `-20%..-48%` from `hipEvent` fork/join below `~25 us`. | `gfx1030` ROCm runtime | Dispatch gap or kernel duration grows materially |
| 1.14 | **`GEMM \|\| Attention` & `GEMM \|\| GDN` prefill overlap, `ub > 512` / vertical `N`-tiling** | `GEMM \|\| Attn` `-0.81%`; `GEMM \|\| GDN` `-2.71%` at `10%` GDN share; `ub > 512` / vertical `N`-tiling `+0.48%` (inside noise). | DaisyRose-27B prefill (`ub=512`) | Model GDN/attention time split shifts substantially |
| 1.15 | **`D6-1` multi-thread/coherent paging & `D6-4` SWAR 12-bit BF16** | `2T/4T` `memcpy` regressed `-2.1%..-37.5%` from DDR4/dispatch contention; `hipHostMallocCoherent` slowed H2D `26.55 -> 23.01 GB/s`; `MADV_HUGEPAGE` was neutral (`77.58` vs `77.53 ms`); SWAR 12-bit BF16 lost `5.81x–7.24x` to `W8_ROW` `sdot4`. | Ryzen 5600X + RX 6800 | Different host CPU memory topology or hardware BF16 ISA |

---

## 2. Quantization & KV Cache

| # | Rejected Approach | Evidence | Scope | `Revisit only if:` |
|---|---|---|---|---|
| 2.1 | **`< 4.0 bpw` weight floor (`W3` / `W4-W3` hybrid)** | Sub-4-bit quantization lost `3.61 dB+` SQNR on 27B, failing the quality bar. | 27B hybrid GDN+GQA | New sub-4-bit codebook beats `W4_G256` SQNR & KLD on 64L |
| 2.2 | **`asym_w4_g256` on silicon** | Beat `sym_w4_g128` by `+0.14 dB` offline, but `63`-VGPR schedule broke `sdot8` ILP on RX 6800 and regressed `+23.7%..+26.8%` on `N=8` verify. | `gfx1030` `M=5120` decode | New register schedule eliminates `sdot8` ILP stall |
| 2.3 | **Uniform `Q4/Q4` KV & `q8_v4asym` KV** | `H_256` `Q4` K degraded `>2x` at `32K`; `q8_v4asym` regressed 64L KLD (`+0.00248`), whereas `Q8/Q8` + `PV1`/`PV3` is both higher quality and `7.1–9.3%` faster than `Q8/Q4` (`V_q4` unpack tax). | Paged GQA KV | Only with shielded sinks/recent pages (`D3b-B` recency-tiered pool) + needle/roofline gate |
| 2.4 | **`D3b-A` dynamic active-set `Q8/Q4` for speed** | Saves `0 MiB` VRAM (`2,176 MiB`), reads `20.0 MiB/L` (more than uniform `Q8/Q8 @ active=8K`'s `17.0 MiB/L`), and pays RDNA2 `Q4` unpack tax. | Active-KV decode speed | Never for decode bandwidth over `Q8/Q8 @ active=8K` |
| 2.5 | **`D5-3` / `D6-2` `ExactFunnel` 3-pass `W4 -> W8_ROW` `lm_head`** | On `128` real post-L63 hidden states (`V=135.4K`), `N=8` candidate union was `13.3%–14.4%` (`3.29–5.23 ms` critical-path PCIe) on greedy and `100.00%` on `Q-5` & `top-p=0.95`. | `W4_H1024` `lm_head` | Only if host-to-GPU bandwidth grows `>4x` or greedy-only narrow use case |
| 2.6 | **`W8` outlier side-slab (`#2`), bit-frozen scale opt (`#6`), & fixed `sq_alpha=0.5`** | Outlier side-slab `+0.08 dB` for `232 MiB`; bit-frozen scale opt `+0.05 dB`; fixed `sq_alpha=0.5` caused all `30` `v0.5` `L04–L18` `ffn_up/down` RTN fallbacks (beaten by `nosq_gptq` on `6/6` probe layers). | 64L 27B GPTQ | Learned per-layer / per-channel alpha with full-64L calibration |
| 2.7 | **In-place `NL4 -> INT4` prefill FFN & dynamic per-token/chunk `A4`/`A8` routing** | In-place `NL4 -> INT4` collapsed (`+0.231` nats); dynamic `A4`/`A8` prefill routing reached only `38.7%` (< `50%` oracle gate) and was non-monotone. | 27B prefill | Retrained/calibrated `NL4`-native `A4` prefill path |
| 2.8 | **Removing `K=17408` FP16 spill, per-256 `A8`, & `FP16` GDN recurrent state** | Removing `K=17408` FP16 spill regressed `+0.002123` KLD; per-256 `A8` regressed `+0.001924`; `FP16` GDN state collapsed (`3.3127` KLD vs `149.62 MiB` FP32 state). | 48 GDN + 16 GQA layers | A trained low-precision GDN state parameterization |

---

## 3. Speculation, Sampling & Long-Context Systems

| # | Rejected Approach | Evidence | Scope | `Revisit only if:` |
|---|---|---|---|---|
| 3.1 | **`Track 5` TreeWY `N=16` & Gear 3 (`N=12, 16`) without `TILE_N=16` kernel** | Sharp target entropy caps `N=16/N=8` oracle at `1.04–1.15x` while `T16` (`57.2 ms`) loses `-1.0%..-13.7%` on code/IF; `N>8` falls back to prefill kernels (`43.07 -> 76.07 ms` @ `4K`). | `goss2` verify step | A dedicated small-N `TILE_N=16` decode kernel exists and target entropy increases |
| 3.2 | **`D1b` 7-step Viterbi & `D1c` sequential `B=2 x N=4` Tree2** | Global 7-step Viterbi hurt `tau` on `8/8` runs (`-0.08..-0.43`); sequential `Tree2` added `+1.7..+2.5 ms` (`a4`) / `+6.0..+7.5 ms` (`mallard`), yielding `-0.4%..-1.0%` at `16K/61K`. | `DFlash2` / `Mallard` verify | Single-pass masked verify kernel eliminates sequential GQA re-reads |
| 3.3 | **Self-drafting (`#5a/#5b`) & SwiGLU dead-tile skipping (`#4`)** | 3-bit self-drafter reads `8.68 GiB/tok` (`~20 ms/tok` vs `DFlash2` `5.0 ms`); SwiGLU dead tiles touch only `2.32%` of decode bytes (`~0.58 ms` ceiling before gather overhead). | 27B decode | Bandwidth math changes (`>1.5 TB/s`) |
| 3.4 | **`D5-4` GPU SRAM `FMMS` & `EntroLUT` serial entropy coding** | Logits D2H is only `0.034–0.168 ms` (`0.10%–0.39%` of step); CPU `GossSampler` fast-path cuts `Q-5` `6.76x` and pure `top-p` `26.92x` bit-exactly (`0` ID/prob diffs). Serial variable-length entropy coding is anti-pattern on Wave32 SIMT. | `V=135,400` sampling | Never for CPU-side sampling |
| 3.5 | **`D6-5` host-backed key index `<= 262K` & `MALL-DMTP` on non-MLA paged KV** | Mean-Key / compressed QSA index takes `<= 128 MiB` through `262K` (fits easily in VRAM); `mall_dmtp` (`flags=0xd`) adds `0.000` `tau` beyond `mtp_k1` on paged `a4`. | `<= 262K` context | Context exceeds `~512K–1M` where index > VRAM budget |
| 3.6 | **`PR6` cold `32K+32K` splice & lexical repetition gating for runaway `xhigh` CoT** | Cold `32K+32K` concatenation spiked `first64` KLD (`0.157–0.180`) and failed `ALPHA` (`9/10` needles); lexical repetition AUROC on runaway CoT was only `0.544–0.678` (use external verifiers instead). | GDN+GQA 64L | Segment-independent training |

---

## 4. Quarantined Reference Benchmarks (Never Re-Open)

Enforced by [`tools/audit_datasets.py`](../tools/audit_datasets.py) and `bin/goss-eval`:

| Quarantined Benchmark / Practice | Reason Closed | Replacement |
|---|---|---|
| `json_real_2k` & `json_tool_2k` | Fail teacher-lowest & precision-monotonicity (restoring tensors to exact BF16 *raised* KLD) | `code_2k`, `prose_2k`, `math_real_2k` |
| `needle_128k` (as KLD/PPL benchmark) | Fails precision-monotonicity (`0.2275` KLD @ `64K`, synthetic filler) | Cloze passkey retrieval accuracy (`5/5`) only |
| `math_cot_2k` | Retired synthetic CoT domain | `math_real_2k` |
| `calib_tokens_v06_64x512` (`seq_len=512` GDN Hessians) | `512`-token sequences corrupt GDN `ssm_beta_alpha` & `ssm_out` Hessians | `seq_len >= 2048` (`calib_md_32x2048`) |
| 6-layer splices into `v0.5` | `±0.002–0.016` co-adaptation noise invalidates quantizer ranking | Full-64L calibration only |
| `code24` (`code_holdout`) | Ceiling-saturated (`24/24`) and unreproducible promptless setup | HumanEval (`164`), IFBench (`300`) |
| `corpus_ids_65536` (`corpus_64k_v1`) | Superseded legacy corpus | `corpus_ext_131k` (`--match-tail 128000 --score-len 512`) |
| Cross-rung single-window dense PPL | Non-comparable across different text windows | Matched-tail scoring (`--match-tail 128000`) |
| `warmup=2` pool-refill decode timing | Measures empty-pool refill (`85.0 tok/s`) rather than steady state | `warmup >= 320` or full multi-turn HTTP throughput |

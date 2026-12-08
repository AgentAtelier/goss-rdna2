# Goss Release Roadmap

> **Historical record:** This document is a consolidation log from bringing the engine, packers, server, and evaluation suite together into one repository. You do **not** need to read it to build, verify, or run Goss — start with [`QUICKSTART.md`](QUICKSTART.md) instead.

Unified multi-branch program to consolidate `goss/` + `goss2/` into one clean, self-contained repository, certify the release build roster, and prepare for public release.

---

## 1. Multi-Branch Program

1. **`branch/repo-foundation-and-build`** *(merged to `main`)*
   - Initialized unified repository layout (`engine/`, `kernels/`, `frontend/`, `packers/`, `eval/`, `presets/`, `tests/`, `tools/`, `docs/`).
   - Decoupled legacy `mooss/build/*.o` and `stroum/` dependencies into self-contained build targets (`183/183` HSACO `SCR=0 / VSpill=0 / SSpill=0`, `8/8` CPU+ASan tests PASS, zero external or machine-specific path deps).
   - Enforced split-TU `-mcumode` (`kernels/src/cu/`) vs `WGP` (`kernels/src/wgp/`) compilation and `SCR=0 / VSpill=0 / SSpill=0` HSACO audit across every GPU object.
2. **`branch/data-formats-and-packers`** *(merged to `main`)*
   - Extended `.goss` to v2 (`include/goss/goss_format.h`, `include/goss/goss_validate.h`, `engine/include/goss2_trunk_probe.hpp`, `packers/goss_verify.cpp`): explicit `trunk_encoding` (`SymW4G256` vs `Nl4I8G256`), `GOSS_FLAG_NL4_LLOYD_I8`, `rope_dim`/`rope_theta`/`rms_norm_eps`/`quant_group_size`/`head_tier`/`head_flags`/`payload_sha256`, while remaining 100% backward-compatible with v1 and `SF1\0`.
   - Unified all packers under `packers/` (`pack_cli.py`, `goss_pack.py`, `pack_mallard.py`, `pack_dmtp.py`, `pack_native_mtp.py`, `pack_w8_gqa_sidecar.py`, `pack_mall_drafter.py`, `calibrate_pack_nl4.py`, `token_remap.py`, `arch_qwen35.py`) with pure-NumPy CPU paths and zero hardcoded machine paths.
   - Rebuilt NL4 v2 trunk (`models/trunks/daisyrose-27b-nl4-i8-g256-p1g.goss`, `64/64 nosq`, `mean3_kld=0.054943` w/ `W8 KVO`, `goss-verify --full-sha256` PASS), decoupled `models/tokenizers/p1g-eu-token-remap-135400.bin`, and staged `17/17 present` artifacts in `models/ARTIFACTS.json`.
   - Audited calibration and evaluation datasets via `tools/audit_datasets.py`: emitted `docs/DATA_AND_PROVENANCE.md` + `docs/DATASET_MANIFEST.json` (`17` datasets, `6` quarantined benchmarks, `0` 16-gram overlap between active calibration and eval sets).
3. **`branch/engine-kernels-and-runtime`** *(merged to `main`, see [BRANCH3_RUNTIME_AUDIT.md](BRANCH3_RUNTIME_AUDIT.md))*
   - Audited engine spine, KV substrate, Mallard MLA KV, and CoW state tree; fixed CoW `fork()` + `LazyEvict` host Mean-Key flush hazard.
   - Merged Layer 0A/0B winners: `PR2` `cu_u4sp` `W4A4` GEMM, `PR4` `PV3` (`f16pv_pscale`) & `PV1` (`fp32pv_opt`), `PR1` `LazyEvict` + `gpu_prefill_topk`, default `--gpu-topk` ON, and pure-CPU `--dry-run` / `--pool auto` ledger sizing (`185/185 SCR=0`, `11,483` CPU+ASan checks PASS, GPU verification PASS under `197 W / -75 mV`).
   - Triaged `D4-3` (deferred to Branch 4), `D3b-B` (deferred Tier C pending Branch 6 gate), and `PR6` (deferred Tier C due to GDN recurrent state).
4. **`branch/speculation-and-vnext`** *(merged to `main`, see [BRANCH4_SPECULATION_AND_VNEXT.md](BRANCH4_SPECULATION_AND_VNEXT.md))*
   - Unified speculative drafters (`SAM`, `Native MTP`, `DFlash2`/`DMTP`, `MALL-DMTP`, `Goss2MallDrafter` `.g2md`) via pure-CPU [`goss2_spec_compat.hpp`](../engine/include/goss2_spec_compat.hpp) (dead-MTP VRAM guard, separate MALL-burst cap tracking, `--max-draft <0..7>`, multi-turn DMTP KV ring hole fix).
   - Evaluated & closed `D4-3` (`flash6_xn` `TN=4` regressed `N=4 -0.85%..-6.52%`, sparse `36K N=8 -1.45%..-3.64%`; reverted cleanly, keeping stock `flash6` default, `185/185 SCR=0`).
   - Certified **`vnext`** (`W4_H1024 + G2ML idx_int8=1 blk_topk=8 + W8o + MTP + MALL-DMTP + SAM` at `128K` `free=1684 MiB`, `594.1 tok/s` `0 GiB H2D` prefill, `5/5` needles, `N=4 42.34 tok/s`, and `vnext+DFlash2+SAM 98.93 tok/s`) plus live `262K` HTTP server (`free=358 MiB`, `cached=96` multi-turn reuse, `197 W / -75 mV`).
5. **`branch/frontend-server-and-api`** *(merged to `main`, see [BRANCH5_FRONTEND_SERVER_AND_API.md](BRANCH5_FRONTEND_SERVER_AND_API.md))*
   - Landed `GossSampler` CPU fast-path (streaming `top_k` min-heap + exact 4-band tail pre-filter, `0` ID/prob diffs, `6.76x` `Q-5`, `26.92x` `pure top-p` on real `8x135400` logits) and deduplicated draft sampling in `goss2_server.cpp`.
   - Aligned `goss-server` defaults (`ub=512`, `--trunk auto|w4|nl4`, `--reasoning-format split|raw`, `MALL-DMTP` default `--max-draft 3`, extended `/health`), isolated `/v1/completions` from thinking fields, fixed `exhausted_mid` stale `logits_` and `inject_think_close` SAM sync, and added all 7 launch presets in [`presets/`](../presets/).
   - Certified live GPU HTTP contract (`goss2_stage4_http.py`, `test_api_contract.py`, `--reasoning-format raw`) under `197 W / -75 mV` (`161.7 tok/s` `Q-5`, `104.7 tok/s` `pure top-p`, `gtt_delta=0`).
6. **`branch/eval-suite-and-certification`** *(merged to `main`, see [BRANCH6_EVAL_AND_CERTIFICATION.md](BRANCH6_EVAL_AND_CERTIFICATION.md))*
   - Consolidated `bin/goss-eval`, `bin/goss-bench-eval`, `eval/scripts/` (`telemetry.py`, `eval_stats.py`, HellaSwag, HTTP throughput, HumanEval, IFBench, GPQA Diamond), and `tests/cpu/test_eval_suite.py` (`185/185 SCR=0`, all CPU+ASan suites PASS).
   - Certified all 7 release presets under `197 W / -75 mV`: 2K KLD precision monotonicity (`nl4-precision 0.0539 < oracle 0.0765 < a4-dflash 0.1478` on `v0`), 64K matched-tail KLD, `10/10` 64K+128K needles across `a4-dflash`/`nl4-precision`/`vnext`/`mallard`, paired HellaSwag `N=500`, 7-preset HTTP contract & greedy SHA-256 parity, `a4-dflash` HumanEval `161/164` (`98.17%`, RTN pack — HumanEval has not been rerun on the GPTQ trunk), and paired `30`-item IFBench/GPQA slices.
   - Added [`packers/splice_goss_head.py`](../packers/splice_goss_head.py), promoted the spliced `v0.5 + W4_H1024` v2 trunk (`models/trunks/daisyrose-27b-w4h1024-p1g.goss`, `21a14dbd...`) cutting `a4-dflash` KLD to `0.0825` 2K / `0.0268` 64K (HellaSwag `69.60%`) and `vnext` KLD to `0.1434` 2K / `0.0695` 64K, certified `nl4+DFlash2` (`70.0–79.5 tok/s` 3/3 bit-exact parity), and closed remaining Component 1 cleanups (`kTdpWatts=197`, multi-bundle `audit_hsaco.py` `185/185` on `bin/goss-server`).
7. **`branch/release-and-public-prep`** *(merged to `main`)*
   - Removed remaining internal/legacy paths, registered `splice-head` in `packers/pack_cli.py`, added [`tools/verify_release.py`](../tools/verify_release.py) and `make release-check` (hygiene, markdown links, packer CLI, and multi-bundle `185/185 SCR=0` audit on linked binaries).
   - Finalized the public documentation suite ([`README.md`](../README.md), [`QUICKSTART.md`](QUICKSTART.md), [`BUILD_OPTIONS.md`](BUILD_OPTIONS.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`HARDWARE_TUNING.md`](HARDWARE_TUNING.md), [`NEGATIVE_RESULTS.md`](NEGATIVE_RESULTS.md), [`DATA_AND_PROVENANCE.md`](DATA_AND_PROVENANCE.md)).
   - Verified pure-CPU clean-checkout reproducibility from a `git archive` export (`make all release-check` PASS) and `--dry-run` across all 7 release presets.

---

## 2. Release Build Roster

| Build | Core Stack | Primary Value |
|---|---|---|
| **`a4-dflash`** | `W4_H1024` + `W4A4` (`cu_u4sp` + `PV3`) + Paged `Q8/Q8` + `DFlash2` + `SAM` | Primary daily / code throughput build |
| **`a4-mtp`** | `W4_H1024` + `W4A4` + Paged `Q8/Q8` + `Native MTP k=2..3` + `SAM` | Long-pool (`~90K`) prose & zero-miss headroom |
| **`mallard`** | `W4_H1024` + `.g2ml` MLA (`active=4K`) + `W8` o-sidecar + `DFlash2` + `SAM` | Ultra-long context (`128K–262K`) in VRAM with zero PCIe paging |
| **`vnext`** | `DaisyRose` `W4_H1024` + distilled `.g2ml` MLA + `W8` o-sidecar + `MALL-DMTP` / `DFlash2` + `SAM` | Flagship end-to-end project thesis (distilled MLA + MALL drafter) |
| **`oracle`** | `W4A8` exact FP32 `P@V` (`PV1`) + `Q8/Q8` + optional `W8` GQA sidecar (`kvo`) | Non-speed parity and stability reference baseline |
| **`nl4-precision`** | `NL4-I8-G256` (`nosq_gptq`) + `W8` GQA sidecar + `Native MTP` + `SAM` | Quantization quality build (`-32.4%` 2K BF16 KLD vs `W4` at `+0 MiB` VRAM) |
| **`minimal`** | Trunk only (`--no-mtp --no-dmtp --sam`) | Minimal reproducible baseline with maximum standalone KV pool |

---

## 3. Build & Runtime Option Taxonomy

- **Tier A — Always-On (Every Build):**
  - Split-TU `-mcumode` / `WGP` compilation + `SCR=0 / VSpill=0 / SSpill=0` HSACO gate on all GPU objects.
  - `--gpu-topk`, `LazyEvict` + `gpu_prefill_topk`, adaptive coalesced `stream_sdma_` paging (`misses > 64`), strict-ascending `attend_prefill_sparse`, `--adaptive-draft` (`N=4<->8`), dead-MTP VRAM guard, `GossSampler` CPU fast-path, `goss2_trunk_probe`, `flash6 split_k=32`, launch-time ledger auto-sizer (`--dry-run` / `--pool auto`), and three-tier OpenAI API validation.
- **Tier B — Standard Defaults (Most Builds, Explicitly Overridable):**
  - `W4_H1024` + `--prefill-a4 all` (`cu_u4sp` + `PV3`; automatic FP32 `P@V` / `PV1` when `--prefill-a4 off`) + `ub=512`.
  - Paged `Q8/Q8 + Mean-Key`, `sparse_prefill=16384`, `active=16384` (quality default) or documented `active=8192` speed profile.
  - `SAM` (`--sam-min-match 4`) + `DFlash2` (code / resident `<=64K`) or `Native MTP k=2..3` (prose / `64K–90K` pool).
- **Tier C — Setup-Specific / Opt-In Builds:**
  - `NL4` + `W8` GQA sidecar (`nl4-precision`), `.g2ml` MLA (`mallard`, `vnext`), `sp8k_dec16k` (`--sparse-prefill 8192`), `D3b-B` recency-tiered `Q8/Q4` pool (pending roofline/needle gate), `PR6` Tier-0 edit splice, and optional host GPU power/undervolt tuning (`HARDWARE_TUNING.md`).

---

## 4. Release Program Status (All 7 Branches Complete)

1. **All 7 consolidation, runtime, speculation, frontend, eval, and release-prep branches are complete and merged into `main`.**
2. **Release verification:** Run `make -j$(nproc) all release-check` (CPU-only) and `./presets/launch.sh <preset> --dry-run` before serving or tagging a release.

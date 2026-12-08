# Branch 4 Speculative Unification, `D4-3` Closeout, & `vnext` Certification (`branch/speculation-and-vnext`)

Consolidation and runtime verification of all speculative drafter tiers (`SAM`, `Native MTP`, `DFlash2`/`DMTP`, `MALL-DMTP`, and `Goss2MallDrafter` `.g2md`), multi-turn DMTP KV ring continuity fixes, `D4-3` cross-`N` `flash6` evaluation & closure, and end-to-end `128K` / `262K` certification of the flagship **`vnext`** build on RX 6800 (`gfx1030`) under the standing **`197 W / -75 mV`** power envelope.

---

## 1. Speculative Unification, Bug Fixes, & Runtime Guards

1. **Unified Pure-CPU Speculative Planner ([`goss2_spec_compat.hpp`](../engine/include/goss2_spec_compat.hpp), [`goss2_native_mtp_format.hpp`](../engine/include/goss2_native_mtp_format.hpp)):**
   - Extracted pure-CPU `G2mtHeader` probing alongside `probe_g2dm_header` and `probe_g2md_header` (zero HIP includes, validated in Stage 0 CPU/ASan tests).
   - Added `resolve_speculative_plan(...)` shared identically by `--dry-run`, `Model::Model()` in [`goss2_server.cpp`](../frontend/src/goss2_server.cpp), and verification harnesses:
     - **Geometry & vocab checks:** Enforces DMTP `target_d_model == geom.d_model`, `vocab_size`, `mask_token_id < vocab_size`, `block_size` in `[2, max_verify_n]`, unique in-range `target_layers`, and Native MTP geometry alignment (`d_model`, `n_heads`, `n_kv_heads`, `head_dim`, `d_ff`).
     - **Dead-MTP VRAM guard:** Automatically ignores unused `--mtp` alongside non-residual `DFlash2` (`!(flags & kG2dmFlagT1Residual)`), recovering `225.11 MiB` VRAM without requiring CLI gymnastics.
     - **T1-residual guard:** Rejects `--dmtp` with `kG2dmFlagT1Residual` (`0x4`) unless `--mtp` and `--mtp-steps >= 1` are present (`--mtp-steps` in `0..4`).
     - **Separate MALL-burst vs total VRAM accounting ([`goss2_ledger.hpp`](../engine/include/goss2_ledger.hpp)):** Tracks `mall_drafter_vram_bytes` (`MALL-DMTP` `77.47 MiB <= 96 MiB` MALL burst cap) separately from total `drafter_vram_bytes` (`MTP + MALL-DMTP = 302.58 MiB`), eliminating false `kMallBurstDrafterCap` rejections on `vnext`.
     - **Narrow `MALL-DMTP` warning:** Emits an explicit warning when a narrow MLA drafter (`d_model=1536 -> 5120`) is paired with a non-Mallard paged-KV trunk.
2. **Multi-Turn DMTP KV Ring Hole Fix ([`goss2_server.cpp`](../frontend/src/goss2_server.cpp)):**
   - Previously, `dmtp_.inject_verify_taps(spine_, k_commit, cur_pos)` was skipped on the final decode step (`!sync_draft`), leaving a `k_commit`-token hole between `spine_.seq_len(live_)` and `dmtp_.kv_len()` when a subsequent turn extended `live_` via prefix reuse.
   - Fixed by unconditionally calling `dmtp_.inject_verify_taps(...)` right after `spine_.commit_verify(...)` on every step, plus adding a `dmtp_.kv_len() != cached` reset guard and abort cleanup in `prepare()`.
3. **Draft Width Control (`--max-draft <0..7>`) & `Goss2MallDrafter` Compilation ([`Makefile`](../Makefile)):**
   - Added `--max-draft <0..7>` (`0` = auto/drafter max) to `goss-server` and reported `spec_mode` + `max_draft` in `--dry-run`, ready banner, and `/health`.
   - Wired `$(BUILD)/engine/goss2_mall_drafter.o` into `ENGINE_OBJS` and verified `.g2md` Nano-EAGLE3 (`82.27 MiB <= 96 MiB`) on GPU.

---

## 2. Pure-CPU `--dry-run` Roster & Negative-Control Matrix

Run with zero GPU devices visible (`ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=`):

| Profile / Control | Outcome | Resolved Pool / Mode | Free VRAM | Notes |
|---|---|---|---|---|
| `vnext-128k` (`W4 + G2ML + W8o + MTP + MALL-DMTP + SAM`, `--max-draft 3`) | `ok=true` (`rc=0`) | `pool=40960`, `mall-dmtp+mtp+sam` | `1677.84 MiB` | `MALL burst = 77.47 MiB <= 96 MiB`; total drafters `302.58 MiB` |
| `vnext-262k` (`ctx=262144`, `pool=16384`, `--max-draft 3`) | `ok=true` (`rc=0`) | `pool=16384`, `mall-dmtp+mtp+sam` | `349.34 MiB` | Full `262K` MLA + `W8o` + `MTP` + `MALL-DMTP` + `SAM` in 16 GiB VRAM |
| `vnext-dflash-128k` (dead `--mtp` guard) | `ok=true` (`rc=0`) | `dflash2+sam` (`mtp=off`) | `994.36 MiB` | Unused `--mtp` auto-ignored alongside `DFlash2` (`-225 MiB`) |
| `a4-dflash --pool auto` (`ctx=163840`) | `ok=true` (`rc=0`) | `pool=65536(auto)`, `dflash2+sam` | `444.09 MiB` | Auto-sized resident+cold paged `Q8/Q8` pool |
| `a4-mtp --pool auto` (`ctx=163840`) | `ok=true` (`rc=0`) | `pool=90112(auto)`, `mtp+sam` | `452.66 MiB` | Long-pool native MTP profile |
| `nl4-precision --pool auto` (`NL4 + W8 kvo + MTP + SAM`) | `ok=true` (`rc=0`) | `pool=77824(auto)`, `mtp+sam` | `414.66 MiB` | Rebuilt `NL4` v2 + `W8 KVO` sidecar |
| `mallard --pool auto` (`Obit-Mallard + G2ML + W8o + DFlash2 + SAM`) | `ok=true` (`rc=0`) | `pool=40960(auto)`, `dflash2+sam` | `366.66 MiB` | `active=4096` (`mallard=on`) |
| `minimal --sam --pool auto` | `ok=true` (`rc=0`) | `pool=98304(auto)`, `sam` | `405.77 MiB` | Maximum standalone KV pool |
| `neg-dmtp-no-mtp` (`dmtp` T1-residual with `--mtp-steps 0`) | Rejected (`rc=1`) | `--dmtp with T1 residual requires --mtp and --mtp-steps >= 1` | — | Mandatory negative control PASS |
| `neg-bad-max-draft` (`--max-draft 8`) | Rejected (`rc=1`) | `Invalid --max-draft` | — | Mandatory negative control PASS |
| `neg-dmtp-wrong-mtp-steps` (`--mtp-steps 5`) | Rejected (`rc=1`) | `Invalid --mtp-steps` | — | Mandatory negative control PASS |

---

## 3. `D4-3` Cross-`N` Cooperative `flash6` Evaluation -> **CLOSED (Reverted)**

Evaluated [`flash6_xn`](../results/branch4_verify_20261207.log) (`TN=4` cooperative Q-tile kernel, `103` VGPRs vs `57` VGPRs in stock `flash6`) in same-lease ABBA sweeps against stock `flash6 split_k=32` under RX 6800 **`197 W / -75 mV`**:

| Case (`pop`, `active`, `N`) | Stock `flash6` (ms) | `flash6_xn` (`TN=4`) (ms) | Speedup vs Stock | Parity / Gate Verdict |
|---|---|---|---|---|
| `4096`, `a=16384`, `N=1` | `33.383` (`29.96 tok/s`) | `33.406` (`29.93 tok/s`) | `-0.07%` | Within noise |
| `4096`, `a=16384`, `N=4` | `35.963` (`111.23 tok/s`) | `36.267` (`110.29 tok/s`) | **`-0.85%`** | `max_abs=0.0` bit-exact; below `+3.0%` gate |
| `4096`, `a=16384`, `N=8` | `40.959` (`195.32 tok/s`) | `40.550` (`197.29 tok/s`) | `+1.00%` | `max_abs=0.0` bit-exact; below `+3.0%` gate |
| `16384`, `a=16384`, `N=1` | `35.875` (`27.87 tok/s`) | `35.871` (`27.88 tok/s`) | `+0.01%` | Within noise |
| `16384`, `a=16384`, `N=4` | `42.043` (`95.14 tok/s`) | `42.991` (`93.04 tok/s`) | **`-2.26%`** | **FAIL (>1% regression)** |
| `16384`, `a=16384`, `N=8` | `54.103` (`147.87 tok/s`) | `52.087` (`153.59 tok/s`) | `+3.73%` | E2E `DFlash2` `+7.98%` (`55.78 -> 60.23 tok/s`), but see union note below |
| `36864`, `a=16384`, `N=4` | `42.401` (`94.34 tok/s`) | `45.167` (`88.56 tok/s`) | **`-6.52%`** | **FAIL (>1% regression)** |
| `36864`, `a=16384`, `N=8` | `54.745` (`146.13 tok/s`) | `55.539` (`144.04 tok/s`) | **`-1.45%`** | **FAIL (regression even at `N=8`)** |
| `36864`, `a=8192`, `N=4` | `38.494` (`103.91 tok/s`) | `40.430` (`98.94 tok/s`) | **`-5.03%`** | **FAIL (>1% regression)** |
| `36864`, `a=8192`, `N=8` | `46.854` (`170.74 tok/s`) | `48.559` (`164.75 tok/s`) | **`-3.64%`** | **FAIL (regression even at `N=8`)** |

**Closeout Decision (`CLOSE`):** `TN=4` raises register pressure (`57 -> 103` VGPRs, halving CU wave occupancy), cuts grid parallelism `4x` on `N=4` (which is exact adaptive-draft `G1` & `MALL-DMTP` operating width), and loses `-1.45%` to `-6.52%` across sparse `36K` shapes due to union pre-pass + per-token causal mask divergence. *(Transparent note: the experimental sparse `use_union` path also showed `max_abs=0.40..1.07` vs stock `flash6`, whereas dense `use_union=false` was `max_abs=0.0`; because `TN=4` already failed structurally on both `N=4` and sparse `36K N=8`, `D4-3` was CLOSED and reverted completely from `kernels/`, `engine/`, and `frontend/` rather than carrying dead speculative kernel complexity.)* Stock `flash6 split_k=32` remains the sole production paged-KV decode/verify attention kernel (`185/185` kernels `SCR=0, VSpill=0, SSpill=0`).

---

## 4. GPU Verification Receipts (`197 W / -75 mV`, `failures=0`)

Executed cleanly via [`tests/gpu/branch4_verify.cpp`](../tests/gpu/branch4_verify.cpp) and live `./bin/goss-server` in an isolated GPU measurement session ([`results/branch4_final_20261207.log`](../results/branch4_final_20261207.log)):

### Check 1: Unified Drafters, Multi-Turn DMTP Continuity, & `Goss2MallDrafter`
| Arm / Test | Configuration | Parity vs `N=1` | Acceptance / KV State | Measured Speed |
|---|---|---|---|---|
| `Check 1a SAM-only` | `W4_H1024`, `code_512`, `N=8` | **`128/128`** (`first_diff=-1`) | `tau=1.103`, `sam_hits=21` | `32.72 tok/s` |
| `Check 1a DFlash2 Turn 1` | `W4_H1024 + DFlash2 + SAM`, `code_512` | **`128/128`** (`first_diff=-1`) | `tau=4.414`, `spine_len=639 == dmtp_kv_len=639` | **`111.08 tok/s`** |
| `Check 1a DFlash2 Turn 2` | Multi-turn suffix extend on same node & `dflash` ring | **`64/64`** (`first_diff=-1`) | `tau=2.462`, `spine_len=715 == dmtp_kv_len=715` | `64.46 tok/s` |
| `Check 1b Native-MTP+SAM` | `W4_H1024 + daisyrose-27b-mtp-nl4-i8-g256.g2mt` (`k=2`) + `SAM` | **`128/128`** (`first_diff=-1`) | `tau=2.286`, `sam_hits=15` | `61.64 tok/s` |
| `Check 1b DMTP+MTP+SAM` | `W4_H1024 + dmtp-qwen38-27b-w4g256-p1g.g2dm` + `MTP` + `SAM` | **`128/128`** (`first_diff=-1`) | `tau=3.879`, `sam_hits=9` | `93.07 tok/s` |
| `Check 1c Goss2MallDrafter` | `daisyrose-27b-mall-drafter-d2048-v32k.g2md` (`prime=63`, `propose=7`) | Valid IDs `true` | `vram=82.27 MiB` (cap `96 MiB`), `k_accept=2` | Smoke PASS |

### Check 2: `vnext` Flagship `128K` Certification (`G2ML + W8o + idx_int8=1 + blk_topk=8`)
- **VRAM Headroom (`Check 2a`):** `hip_free_mib = 1684.00 MiB` (`mall_dmtp_mib = 77.47 MiB <= 96 MiB`, `mtp_mib = 225.11 MiB`).
- **`MALL-DMTP+MTP+SAM` Width Comparison (`max_draft=7` vs `--max-draft 3`):**
  - `N=8` (`max_draft=7`): **`128/128`** (`first_diff=-1`), `tau=1.753`, `sam_hits=23`, **`38.22 tok/s`**.
  - `N=4` (`--max-draft 3`): **`128/128`** (`first_diff=-1`), `tau=1.753`, `sam_hits=23`, **`42.34 tok/s`** (**`+10.8%`** faster than `N=8`, confirming the `TILE_N=4 -> 8` cliff for non-selector narrow `MALL-DMTP`; recommend `--max-draft 3` with `MALL-DMTP`).
- **`128K` Zero-H2D Prefill & 5-Depth Cloze Needles (`needle_128k_ids.csv`):**
  - Prefill (`126,221` tokens): **`212.46 s` (`594.1 tok/s`, `H2D=0.00 GiB`)**.
  - Needles (`FOXTROT 10%`, `GOLF 30%`, `HOTEL 50%`, `INDIA 70%`, `JULIET 90%`): **`5/5 PASS`** (`4729`, `8306`, `1954`, `6283`, `9517`).
- **`Check 2b vnext + DFlash2 + SAM`:** `hip_free_mib = 998.00 MiB` (dead `--mtp` excluded), **`128/128`** (`first_diff=-1`), `tau=4.414`, `sam_hits=9`, **`98.93 tok/s`**.

### Check 3: Live `262K` `vnext` HTTP Server Contract
- **Launch config:** `bin/goss-server --model daisyrose-27b-w4h1024-p1g.goss --mallard daisyrose-27b-vnext-mla.g2ml --w8-gqa daisyrose-27b-vnext-w8o-sidecar.bin --w8-gqa-mode o --mtp daisyrose-27b-mtp-nl4-i8-g256.g2mt --mtp-steps 2 --dmtp daisyrose-27b-mall-dmtp.g2dm --max-draft 3 --sam --ctx 262144 --pool 16384 --active 16384 --ub 512 --prefill-a4 all --mallard-idx-int8 --mallard-block-topk 8 --no-sha256`
- **`/health` (`200 OK`):** `ctx=262144`, `mallard=true`, `mallard_idx_int8=true`, `mallard_block_topk=8`, `w8_gqa="o"`, `spec_mode="mall-dmtp+mtp+sam"`, `max_draft=3`, `dmtp=true`, `dmtp_narrow=true`, `mtp=true`, `sam=true`, **`vram_free_mib=358.0`**.
- **2-Turn `/v1/completions` Prefix Reuse:** Turn 1 (`cached=0`, `gen=32`, `tau=2.0`, `51.69 tok/s`) -> Turn 2 (`cached=96 > 0`, `gen=32`, `tau=2.133`, `55.39 tok/s`) PASS.
- **Contract Suite:** `python3 tests/http/goss2_stage4_http.py http://127.0.0.1:18084 --ctx 262144 --expect-draft --short` PASS (`One-page context decode and cold replay PASS.`), followed by clean `SIGTERM` (`server_exit_rc=0`).

### Power, Clocks, CPU Gate, & GPU Hygiene
- **Telemetry (`0.2 s` sampler, `1,283` samples):** `power_cap_uw=197000000` (`197 W / -75 mV`), `sclk_med=2320.0 MHz`, `sclk_max=2320 MHz`, `power_med=196.0 W`, `power_max=199.0 W`.
- **Hygiene:** `pre_gtt_bytes = 19,849,216` -> `post_gtt_bytes = 19,849,216` (`gtt_delta_bytes = 0`), `pre_vram_bytes = 17,276,928` -> `post_vram_bytes = 17,276,928`, post-run GPU memory check: `0` strays.
- **CPU-only `make all` (`SCR=0` & Unit Tests):** `185/185` kernels `SCR=0, VSpill=0, SSpill=0`; `goss2-stage0-test` & `goss2-stage0-test-san` `11,529/11,529 PASS`; all C++ suites & `tests/cpu/test_packers.py` (`32/32`) PASS.

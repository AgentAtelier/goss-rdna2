# Branch 3 Runtime Audit & Merge Receipts (`branch/engine-kernels-and-runtime`)

Runtime consolidation of the Layer 0A/0B prefill & decode winners onto the clean-sheet RX 6800 (`gfx1030`) engine, CoW/KV/spine audit, launch-time `--dry-run` / `--pool auto` ledger sizing, and end-to-end verification under the standing **`197 W / -75 mV`** power envelope.

---

## 1. Engine & Substrate Audit

Inspected [`goss_loader.cpp`](../engine/src/goss_loader.cpp), [`goss2_spine.cpp`](../engine/src/goss2_spine.cpp), [`goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp), [`goss2_mallard_kv.cpp`](../engine/src/goss2_mallard_kv.cpp), [`goss2_state_tree.hpp`](../engine/include/goss2_state_tree.hpp), and [`goss2_trunk_probe.hpp`](../engine/include/goss2_trunk_probe.hpp):

1. **Zero legacy paths & clean `.goss` v2 validation:** No legacy `mooss`, `stroum`, dense KV, or GGUF fallback paths exist. Both `GossLoader` and `probe_goss_file_info` validate `.goss` v1 and v2 containers (including explicit `Nl4I8G256` vs `SymW4G256` nibble/header discrimination).
2. **Mallard CoW freeze/rollback (`goss2_mallard_kv.cpp`):** Branch freeze, logical sequence-length rollback, and CoW fork state isolation are consistent.
3. **CoW `fork()` + `LazyEvict` host-mirror hazard (fixed):** Under `PrefillFlushMode::LazyEvict`, completed 64-token pages stay in VRAM without eager D2H writes, leaving `kmean_chunks_` empty on host until eviction. Because `sync_branch_meankeys()` uploads `d_kmean` from host `kmean_chunks_` on `activate()`, switching between forked branches could otherwise miss un-flushed Mean-Key chunks. Fixed in [`goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp) via `cold_valid_` bit-tracking and flushing all un-flushed completed pages during `fork()`. Verified bit-exact (`parent max_abs=0`, `child max_abs=0`) under oversubscribed `fork()`.
4. **`--pool auto` double-count hazard (fixed in frontend):** `Goss2Spine::init()` adds verify/tap workspace bytes onto `cfg_.ledger.verify_workspace_bytes`. In [`goss2_server.cpp`](../frontend/src/goss2_server.cpp), `--pool auto` runs `auto_size_pool_tokens(...)` on a temporary `LedgerConfig` copy before `spine_.init(spine_cfg)` so `verify_workspace_bytes` is never double-counted.

---

## 2. Merged Layer 0A/0B Winners & CLI Features

- **`PR2` `cu_u4sp` `W4A4` GEMM ([`kernels/src/cu/goss2_kernels_cu.hip`](../kernels/src/cu/goss2_kernels_cu.hip)):** Ported `SW=128, SA=64` XOR-swizzled LDS layout, unroll-4 K-loop, and early `D_wg/D_ag` prefetch into `goss2_gemm_w4a4_g256_1p_8x4_db_body`.
- **`PR4` `PV3` (`f16pv_pscale`) & `PV1` (`fp32pv_opt`) ([`kernels/src/cu/kernels_paged_kv_cu.hip`](../kernels/src/cu/kernels_paged_kv_cu.hip)):** Added per-tile power-of-2 P-rescaled `FP16` `fdot2` path `gqa_flash_prefill_paged_q8q8_kernel<true>` (`PV3`) alongside lossless `FP32` `P@V` (`PV1`). `PrefillPvMode::Auto` (default) uses `PV3` on `W4A4` prefill chunks and `PV1` on `W4A8`/Final-Token Guard (`use_a4`), configurable via `--prefill-pv auto|fp32|f16_pscale`.
- **`PR1` `LazyEvict` + `gpu_prefill_topk` ([`engine/src/goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp), [`kernels/src/cu/kernels_paged_kv_cu.hip`](../kernels/src/cu/kernels_paged_kv_cu.hip)):** Added `prefill_topk_meankey_build_plist_kernel`, `PendingD2h`, `VictimFlush`, `cold_valid_`, default `PrefillFlushMode::LazyEvict` (`--prefill-flush lazy|async|sync`), and default `gpu_prefill_topk=true` (`--[no-]gpu-prefill-topk`).
- **Default `--gpu-topk` ON + Launch-Time Auto-Sizer ([`engine/include/goss2_ledger.hpp`](../engine/include/goss2_ledger.hpp), [`frontend/src/goss2_server.cpp`](../frontend/src/goss2_server.cpp)):** Changed `--gpu-topk` default from `false` to `true`, added `auto_size_pool_tokens(...)`, `--pool auto`, and pure-CPU `--dry-run` (zero HIP calls) with CPU size estimators in [`goss2_native_mtp.hpp`](../engine/include/goss2_native_mtp.hpp), [`goss2_dmtp.hpp`](../engine/include/goss2_dmtp.hpp), and [`goss2_w8_gqa_sidecar.hpp`](../engine/include/goss2_w8_gqa_sidecar.hpp).

---

## 3. Staged Upgrade Triage (`D4-3`, `D3b-B`, `PR6`)

| Candidate | Decision | Rationale |
|---|---|---|
| **`D4-3`** (cross-`N` `flash6` decode/verify attention) | **Deferred (Branch 4)** | Existing `flash6 split_k=32` already passes decode attention at `SCR=0`; cross-`N` batching across `N=4..8` draft trees couples directly with the Branch 4 drafter/verify harness and should be benchmarked against real `DFlash2`/`MALL-DMTP` shapes there. |
| **`D3b-B`** (static recency-tiered `Q8/Q4` KV pool) | **Deferred (Tier C opt-in)** | Current `Q8/Q8` paged KV + `LazyEvict` + `--pool auto` already fits `69.6K` (`a4-dflash`) to `86.0K` (`nl4-precision`) tokens in VRAM, and Mallard MLA covers `160K–262K` in VRAM. Tiered `Q8/Q4` requires a Branch 6 needle/KLD quality gate before shipping as an opt-in profile. |
| **`PR6`** (Tier-0 mid-prompt edit splice) | **Deferred (Tier C opt-in)** | 3:1 GDN recurrent state cannot be spliced mid-sequence without re-prefilling from the edited offset (only prefix CoW checkpoints are lossless); defer to Branch 5 session-cache design if multi-turn editing workloads require it. |

---

## 4. Verification Receipts

### CPU Gate & HSACO Audit (No GPU Visible)
- **Command (`env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=`):** `make all -j$(nproc)`
- **HSACO Audit:** `[AUDIT SUMMARY] PASS (7 object(s), 185 kernel(s) SCR=0, VSpill=0, SSpill=0)` (`kernels_paged_kv_cu.o` `6 -> 8` kernels for `PV3` + `prefill_topk_meankey_build_plist_kernel`).
- **CPU + ASan Unit Suites:** `goss2-stage0-test` and `goss2-stage0-test-san` (`11,483` checks, `0` failures, including `test_auto_pool_sizing`), `goss-container-test`, `goss-digest-test`, `goss-request-test`, `goss-tools-test`, `goss-stream-test`, `goss-penalty-test`, `goss-ledger-cli`, and `tests/cpu/test_packers.py` (`32/32`) — all PASS.

### Pure-CPU `--dry-run --pool auto` Verification
| Profile | Args Summary | Result | Resolved `pool` | Free Headroom |
|---|---|---|---|---|
| `a4-dflash` | `w4h1024-p1g.goss` + `dflash2-qwen38-27b-w4g256-p1g.g2dm` (`--trunk w4 --prefill-a4 all`) | `ok=true` (rc=0) | `69632(auto)` | `390.17 MiB` |
| `nl4-precision` | `daisyrose-27b-nl4-i8-g256-p1g.goss` + `mtp-nl4-i8-g256.g2mt` + `w8-gqa-sidecar.bin` (`--w8-gqa-mode kvo --trunk nl4`) | `ok=true` (rc=0) | `77824(auto)` | `414.66 MiB` |
| `mallard` | `obit-mallard-1.0-27b-w4h1024-p1g.goss` + `w8mla.g2ml` + `w8o-sidecar.bin` (`--trunk w4`) | `ok=true` (rc=0) | `40960(auto)` (`mallard=on`) | `1440.30 MiB` |
| Negative controls | T1-residual DMTP without `--mtp` / fixed `--ctx 163840 --pool 163840` | Rejected (`rc=1` / `ok=false, rc=2`) | — | `-1720.05 MiB` (blocked) |

### GPU Verification Window (`tests/gpu/branch3_verify.cpp`, `ROCR_VISIBLE_DEVICES=1`)
**Envelope:** RX 6800 (`gfx1030`, `device=0x73bf`, `/sys/class/drm/card0/device`), standing **`197 W / -75 mV`**, isolated GPU measurement session (`[BRANCH3 GPU VERIFY] PASS (failures=0)`):

1. **Check 1a (`PR1` Resident Sparse Parity):**
   - *Condition:* `w4h1024-p1g.goss` (`--trunk w4`), `PrefillA4Mode::Off`, `PrefillPvMode::Fp32Opt`, `ctx=8192, pool=8192, active=2048, sparse_prefill=3072, ub=256`, `L=4096` + 4 decode steps (`LazyEvict + gpu_prefill_topk + gpu_topk` vs `StockSync + CPU topk`).
   - *Result:* `prefill max_abs=0`, `decode4 max_abs=0`, `pr1_d2h_bytes=0` vs `ref_d2h_bytes=144,703,488`, `gpu_prefill_topk_calls=64`, negative control (`1`-token edit) `max_abs=0.147316`.
2. **Check 1b (`PR1` Oversubscribed Eviction + CoW `fork()` Parity):**
   - *Condition:* `w4h1024-p1g.goss` (`--trunk w4`), `ctx=12288, pool=4096, active=2048, sparse_prefill=3072, ub=256`, `L=5120` (`fork()` at `4608`, parent `+512` + 4 decode, child `+64` + 4 decode).
   - *Result:* `parent max_abs=0`, `child max_abs=0`, `flush_evict_pages=4832`, `flush_d2h_bytes=170,655,744`.
3. **Check 2 (`PR2 cu_u4sp` + `PR4 PV3` vs `PV1`):**
   - *Condition:* `w4h1024-p1g.goss` (`--trunk w4`), `PrefillA4Mode::All`, `ctx=24576, pool=24576, active=16384, sparse_prefill=16384, ub=512`, tokenized `engine/src/goss2_spine.cpp` code corpus.
   - *Result (`L=4096`):* `PV3_Auto=3.242 s (1263.4 tok/s)` vs `PV1_FP32=3.326 s (1231.4 tok/s)`, `kld=0.000591`, `max_abs=2.7592`, `top1=348/348`, `bad=0/0`.
   - *Result (`L=16384`):* `PV3_Auto=15.724 s (1041.9 tok/s)` (`+8.0%`) vs `PV1_FP32=16.986 s (964.6 tok/s)`, `kld=0.000026`, `max_abs=3.9691`, `top1=91678/91678`, `bad=0/0`.
4. **Check 3 (Live Rebuilt NL4 v2 + W8 GQA `kvo` + `--pool auto` Completion):**
   - *Condition:* `models/trunks/daisyrose-27b-nl4-i8-g256-p1g.goss` (`--trunk nl4`, `head_tier=W8_ROW`, SHA-256 `f055c1c2...`) + `daisyrose-27b-w8-gqa-sidecar.bin` (`W8GqaMode::KvAndOut`, 3-slot SDMA ring), `ctx=163840, active=16384, sparse_prefill=16384, ub=256`.
   - *Result:* `resolved_pool=86016`, `hip_free_mib=404.00`, 64 greedy tokens at `27.58 tok/s` emitting valid Euclid `int gcd(int a, int b)` C++ implementation.
5. **Postflight Hygiene:** `gtt_delta=0` (`19,849,216 B -> 19,849,216 B`), `card0 vram_used=17,276,928 B` (`16.48 MiB <= 256 MiB` after async kernel teardown), `lent: no`, `0` strays on `/dev/kfd` or `renderD129`.

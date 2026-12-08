# Build & Preset Roster — option tiers, CLI flags and the 4-tier VRAM ledger

Canonical reference for the 7 certified release builds, Tier A/B/C build and runtime options, `bin/goss-server` CLI flags, [`presets/launch.sh`](../presets/launch.sh) environment toggles, and the 4-tier RX 6800 (`gfx1030`) hardware resource ledger.

---

## 1. Release Build Roster (`presets/`)

All 7 release presets are self-contained under [`presets/`](../presets/README.md) and certified under the standing RX 6800 **`197 W / -75 mV`** envelope:

| Build | Trunk & Head | Attention / KV Mode | Drafter(s) (`max_draft`) | Resolved `pool` / `active` | Live Free VRAM | Primary Workload |
|---|---|---|---|---:|---:|---|
| **`a4-dflash`** | `DaisyRose` `v0.5` GPTQ `W4` + `W4_H1024` + `W4A4 all` (`PV3`) | Paged `Q8/Q8` + Mean-Key | `DFlash2` + `SAM` (`7`, adaptive `4<->8`) | `65536(auto)` / `16384` | `464.0 MiB` | General-purpose throughput preset |
| **`a4-mtp`** | `DaisyRose` GPTQ `W4` + `W4_H1024` + `W4A4 all` (`PV3`) *(HTTP row measured on RTN pack)* | Paged `Q8/Q8` + Mean-Key | `Native MTP k=2` + `SAM` (`7`) | `90112(auto)` / `16384` | `400.0 MiB` | Long-pool (`~90K`) prose & zero-miss |
| **`mallard`** | `Obit-Mallard` `W4_H1024` + `W4A4 all` (`PV3`) | `.g2ml` MLA + `W8 o` sidecar | `DFlash2` + `SAM` (`7`, adaptive `4<->8`) | `40960` / `4096` (`128K` ctx) | `750.0 MiB` | `128K` in VRAM (`0` H2D) |
| **`vnext`** | `DaisyRose` `v0.5` GPTQ `W4` + `W4_H1024` + `W4A4 all` (`PV3`) | Distilled `.g2ml` (`idx_int8=1`, `blk=8`) + `W8 o` | `MTP k=2` + `MALL-DMTP` + `SAM` (`3`) | `40960` / `16384` (`128K` ctx) | `1688.0 MiB` | `128K` / `262K` operational MLA |
| **`oracle`** | `DaisyRose` `W4` + `W8_ROW` head + `W4A8` (`PV1`) | Paged `Q8/Q8` + `W8 kvo` sidecar | None (`--no-sam`) | `81920(auto)` / `16384` | `488.0 MiB` | Reference parity & quality baseline |
| **`nl4-precision`** | `DaisyRose` `NL4-I8-G256` GPTQ (`W8_ROW`) + `W4A8` (`PV1`) | Paged `Q8/Q8` + `W8 kvo` sidecar | `Native MTP k=2` + `SAM` (`7`) | `73728(auto)` / `16384` | `496.0 MiB` | Quantization quality (`-34.7%` 2K KLD vs `a4-dflash` GPTQ) |
| **`minimal`** | `DaisyRose` GPTQ `W4` + `W4_H1024` + `W4A4 all` (`PV3`) *(HTTP row measured on RTN pack)* | Paged `Q8/Q8` + Mean-Key | `SAM` only (`7`) | `94208(auto)` / `16384` | `500.0 MiB` | Minimal standalone max-pool baseline |

*Opt-in high-context / high-speed configurations:*
- **`vnext` at `262K` full VRAM:** `CTX=262144 POOL=16384 ./presets/launch.sh vnext` (`358.0 MiB` live free VRAM, `0 GiB` H2D paging).
- **`nl4-precision + DFlash2 + SAM`:** `MTP_MODEL="" DMTP_MODEL=models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm ./presets/launch.sh nl4-precision` (`pool=53248`, `424.0 MiB` free, `+17%..+42%` decode over `mtp+sam`, 3/3 bit-exact greedy parity).
- **`a4-dflash` speed profile (`<= 96K`):** `SPEED_ACTIVE8K=1 ./presets/launch.sh a4-dflash` (`active=8192`, `sparse_prefill=16384`).

---

## 2. Option Tier Taxonomy

### Tier A — Always-On (Compiled / Enforced on Every Build)

| Feature | Implementation | Role |
|---|---|---|
| Split-TU compilation & HSACO gate | [`Makefile`](../Makefile), [`tools/audit_hsaco.py`](../tools/audit_hsaco.py) | Compiles `-mcumode` (`kernels/src/cu/`) vs `WGP` (`kernels/src/wgp/`) and enforces `185/185` `SCR=0, VSpill=0, SSpill=0` on both `.o` objects and linked `bin/goss-*` binaries |
| GPU Top-K & `LazyEvict` | [`engine/src/goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp) | On-GPU Mean-Key scoring and prefill Top-K (`--gpu-topk`, `--gpu-prefill-topk`), deferring cold D2H until eviction |
| Coalesced async SDMA paging | [`engine/src/goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp) | Double-buffered `stream_sdma_` transfer gated to `misses > 64` |
| Ascending sparse prefill | [`engine/src/goss2_kv_substrate.cpp`](../engine/src/goss2_kv_substrate.cpp) | Strict ascending logical page order in `attend_prefill_sparse` |
| Adaptive draft gear-shifter | [`frontend/src/goss2_server.cpp`](../frontend/src/goss2_server.cpp) | `G1 (N=4) <-> G2 (N=8)` greedy selector thresholded by acceptance probability |
| Speculative planner & dead-MTP guard | [`engine/include/goss2_spec_compat.hpp`](../engine/include/goss2_spec_compat.hpp) | Validates geometry/vocab, auto-drops unused `--mtp` alongside non-residual `DFlash2` (`-225.11 MiB`), enforces `--max-draft 3` default for narrow `MALL-DMTP` |
| `GossSampler` CPU fast-path | [`frontend/include/goss_sampler.hpp`](../frontend/include/goss_sampler.hpp) | Streaming `top_k` min-heap + exact 4-band tail pre-filter (`6.76x` `Q-5`, `26.92x` pure `top-p`, zero ID/prob diff) |
| `.goss` v2 container & trunk probe | [`engine/include/goss2_trunk_probe.hpp`](../engine/include/goss2_trunk_probe.hpp) | Explicit v2 `trunk_encoding` validation plus nibble-histogram disambiguation for v1 trunks |
| `flash6 split_k=32` | [`kernels/src/cu/kernels_paged_kv_cu.hip`](../kernels/src/cu/kernels_paged_kv_cu.hip) | Fixed `split_k = 32` paged-KV decode/verify attention |
| Launch-time 4-tier ledger auto-sizer | [`engine/include/goss2_ledger.hpp`](../engine/include/goss2_ledger.hpp) | Pure-CPU `--dry-run` and `--pool auto` VRAM sizing |
| Three-tier OpenAI API validation | [`frontend/src/goss2_server.cpp`](../frontend/src/goss2_server.cpp) | Strict HTTP 400 on invalid params, clean accept on supported params, `X-Goss-Ignored-Params` header on unimplemented OpenAI fields |

### Tier B — Standard Defaults (Overridable per Preset or Flag)

| Option | Default | Notes |
|---|---|---|
| Trunk & quant | `W4_H1024` + `--prefill-a4 all` + `--prefill-pv auto` | Uses `cu_u4sp` `W4A4` + `PV3` (`f16pv_pscale`) on prefill chunks and lossless FP32 `P@V` (`PV1`) on `W4A8` / final-token guard (`--prefill-a4 off` selects `PV1` automatically) |
| Prefill batching & flush | `--ub 512`, `--prefill-flush lazy` | `--ub` range `8..512`; flush modes `lazy\|async\|sync` |
| Active & prefill KV windows | `--active 16384`, `--sparse-prefill 16384` | `active=16384` quality default (`34 MiB/L < 64 MiB` MALL cap); `active=8192` speed profile for `<= 96K` |
| Drafters & SAM | `--sam`, `--sam-min-match 4` | `DFlash2` (`<= 64K` / code) or `Native MTP k=2` (`64K–90K` / prose); `SAM` auto-disables when penalties are active |
| Reasoning output | `--reasoning-format split`, `--default-reasoning-effort medium`, `--default-thinking-budget 1024`, `--default-max-tokens 2048` | `split` populates `reasoning_content` separately from `content`; `raw` emits `<think>...</think>` inline |

### Tier C — Setup-Specific / Opt-In

| Option / Mode | Status | Scope & Notes |
|---|---|---|
| `NL4-I8-G256` + `W8` GQA `kvo` | Shipped (`nl4-precision`) | Lowest 2K/64K KLD (`0.0539` / `0.0175`), `+0 MiB` trunk size vs `W8_ROW`, optional `DFlash2` pairing |
| `.g2ml` MLA (`128K` / `262K`) | Shipped (`mallard`, `vnext`) | `0 GiB` H2D paging through `262K`; `vnext` enables `--mallard-idx-int8` and `--mallard-block-topk 8` |
| `SPEED_ACTIVE8K=1` (`active=8192`) | Opt-in (`launch.sh`) | Cuts `16K–64K` decode misses and improves `N=4/8` (`172.7 tok/s` `N=8` @ `64K` vs `147.4 tok/s` at `a=16K`) |
| `sp8k_dec16k` (`--sparse-prefill 8192`) | Opt-in CLI flag | Lifts `64K` prefill to `990.0 tok/s` (`PV3`, `64K KLD 0.0388`, `10/10` needles) |
| Host GPU power / undervolt | Opt-in host config | Standing `197 W / -75 mV` envelope; see [`HARDWARE_TUNING.md`](HARDWARE_TUNING.md) |
| `D3b-B` recency-tiered `Q8/Q4` pool | Deferred (research) | Measured `-44%..-46%` pool VRAM in simulation; awaiting `Q4_g32` roofline & `128K` needle gate |
| `PR6` Tier-0 mid-prompt edit splice | Deferred (research) | Tier-0 GDN + Pre-RoPE KV splice validated for mid-prompt edits (`KLD 0.001–0.002`); cold `32K+32K` concatenation routed to cloud tuning |

---

## 3. Complete `bin/goss-server` CLI Reference

Source of truth: [`frontend/src/goss2_server.cpp`](../frontend/src/goss2_server.cpp).

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--model` | `<path>` | *(required)* | Trunk `.goss` v1/v2 container path |
| `--tokenizer` | `<path>` | *(required)* | Hugging Face `tokenizer.json` path |
| `--trunk` | `auto \| w4 \| nl4` | `auto` | Trunk quantization format (`auto` probes `.goss` header & nibbles; explicit `w4`/`nl4` hard-fails on mismatch) |
| `--mallard` | `<path>` | `""` | Optional `.g2ml` MLA sidecar (replaces paged GQA KV) |
| `--mallard-idx-int8` / `--no-mallard-idx-int8` | bool | off | Enable INT8 compressed indexer keys (on in `vnext`) |
| `--mallard-block-topk` | `1 \| 8` | `1` | Mallard indexer block granularity (`8` in `vnext`) |
| `--w8-gqa` | `<path>` | `""` | Optional `G2W8` `W8_ROW` GQA sidecar (`.bin`) |
| `--w8-gqa-mode` | `off \| kv \| o \| kvo` | `kvo` (paged) / `o` (Mallard) | Which GQA projections use the `W8_ROW` sidecar |
| `--mtp` | `<path>` | `""` | Native MTP drafter (`.g2mt`) |
| `--mtp-steps` | `0..4` | `0` (if no `--mtp`) | Number of Native MTP speculative steps (`2` in `a4-mtp`, `vnext`, `nl4-precision`) |
| `--dmtp` | `<path>` | `""` | DFlash2 / DMTP / MALL-DMTP drafter (`.g2dm`) |
| `--max-draft` | `0..7` | `0` (`auto`: `3` for narrow `MALL-DMTP`, else drafter max) | Cap speculative draft width (`N = max_draft + 1`) |
| `--sam` / `--no-sam` | bool | off (auto-on if `--mtp`/`--dmtp`) | Enable/disable suffix-automaton draft matcher |
| `--sam-min-match` | `1..16` | `4` | Minimum SAM suffix match length |
| `--adaptive-draft` / `--no-adaptive-draft` | bool | on | Enable `N=4 <-> N=8` adaptive draft gear-shifter |
| `--host` | `<ip>` | `127.0.0.1` | HTTP bind address (no built-in auth/TLS; keep `127.0.0.1` unless behind an authenticating reverse proxy) |
| `--port` | `1..65535` | `8080` | HTTP bind port |
| `--ctx` | `64..262144` | `163840` | Maximum context length |
| `--pool` | `auto \| 64..262144` (mult of 64) | `40960` | Resident VRAM KV pool tokens (`auto` sizes to available VRAM headroom) |
| `--active` | `64..65536` (mult of 64) | `16384` | Active Top-K KV tokens per decode step |
| `--sparse-prefill` | `0..262144` | `16384` | Sparse Top-K threshold during prefill (`0` = dense prefill) |
| `--ub` | `8..512` | `512` | Micro-batch prefill width |
| `--prefill-a4` | `off \| all \| ffn` | `off` (server default; `all` in `a4-*`/`mallard`/`vnext`/`minimal` presets) | `W4A4` prefill GEMM scope |
| `--prefill-pv` | `auto \| fp32 \| f16_pscale` | `auto` | GQA prefill `P@V` precision (`auto` = `PV3` for `W4A4`, `PV1` for `W4A8`) |
| `--prefill-flush` | `lazy \| async \| sync` | `lazy` | Cold KV host-mirror flush mode (`LazyEvict`, `AsyncSdma`, `StockSync`) |
| `--gpu-topk` / `--no-gpu-topk` | bool | on | On-GPU Mean-Key decode Top-K |
| `--gpu-prefill-topk` / `--no-gpu-prefill-topk` | bool | on | On-GPU Mean-Key prefill Top-K |
| `--default-max-tokens` | `1..262144` | `2048` | Default request `max_tokens` when omitted |
| `--default-thinking-budget` | `0..262144` | `1024` | Default request thinking token budget |
| `--default-reasoning-effort` | `low \| medium \| high \| xhigh` | `medium` | Default reasoning effort tier |
| `--reasoning-format` | `split \| raw` | `split` | `split` returns `reasoning_content` + `content`; `raw` keeps `<think>...</think>` inline |
| `--no-sha256` | bool | off | Skip full payload SHA-256 verification on startup for fast warm restarts |
| `--dry-run` | bool | off | Pure-CPU container probe, speculative compatibility check, and 4-tier VRAM ledger report (zero GPU calls) |

### `presets/launch.sh` Environment Toggles

| Variable | Effect |
|---|---|
| `BENCH_Q5=1` | Sets `REASONING_EFFORT=xhigh`, `THINKING_BUDGET=32768`, `DEFAULT_MAX_TOKENS=32768` |
| `SPEED_ACTIVE8K=1` | Overrides `ACTIVE=8192` |
| `NO_SHA256=1` | Passes `--no-sha256` |
| `HOST`, `PORT`, `CTX`, `POOL`, `ACTIVE`, `SPARSE_PREFILL`, `UB`, `MAX_DRAFT`, `REASONING_FORMAT`, `ROCR_VISIBLE_DEVICES` | Override the corresponding preset variable (set `ROCR_VISIBLE_DEVICES=1` on dual-GPU hosts where device `0` is display) |

---

## 4. 4-Tier RX 6800 Resource Ledger Invariants

Enforced before GPU allocation by [`engine/include/goss2_ledger.hpp`](../engine/include/goss2_ledger.hpp) and [`engine/include/goss2_hw.hpp`](../engine/include/goss2_hw.hpp):

| Tier | Budget / Constant | Value | Enforcement Rule |
|---|---|---|---|
| **Tier 1 (MALL `128 MiB`)** | Active GQA KV / layer cap | `<= 64 MiB/L` | Refuses `active_tokens > 30,117` @ `Q8/Q8`; `active=16384` uses `34 MiB/L` |
| **Tier 1 (MALL `128 MiB`)** | MALL burst drafter cap | `<= 96 MiB` | Enforced when `drafter_expects_mall=true` (`MALL-DMTP` `77.47 MiB`, `.g2md` `82.27 MiB`) |
| **Tier 1 (MALL `128 MiB`)** | `pool / active` ratio | `>= 1.5x` | Warning if `< 1.5x` to prevent Gate S2 pool thrashing |
| **Tier 2 (VRAM `16,185 MiB`)** | Trunk + head arena | `12,138.51 MiB` (`W4_H1024`) / `12,464.42 MiB` (`W8_ROW`) | Probed per file (`W4_H1024` saves `325.92 MiB`) |
| **Tier 2 (VRAM `16,185 MiB`)** | Fixed FP32 GDN state (`48L`) | `149.62 MiB` | Constant across all context lengths |
| **Tier 2 (VRAM `16,185 MiB`)** | Free VRAM floor / default reserve | `256 MiB` floor / `384 MiB` reserve | Hard startup fail below `256 MiB` free (prevents GTT spill) |
| **Tier 3 (PCIe Gen4 SDMA)** | Async shadow behind `[3xGDN -> 1xGQA]` | `272 MiB/step` (`N=1`) / `544 MiB/step` (`N=8`) | `W8` GQA sidecar (`20 MiB/block`) + cold KV misses ride behind compute |
| **Tier 4 (Host DDR4)** | Default host RAM budget | `13,824 MiB` (`13.5 GiB`) | Covers host FP16 `token_embd` (`1,322.27 MiB`), cold paged KV, `4` GDN CoW snapshots (`~598 MiB`), and bounce buffers |

# Branch 5 Frontend, Server Defaults, & OpenAI API (`branch/frontend-server-and-api`)

Landing of the `D5-4` `GossSampler` CPU fast-path, Tier A/B `goss-server` alignment (including `MALL-DMTP` default `--max-draft 3`, `ub=512`, `--trunk auto|w4|nl4`, `--reasoning-format split|raw`), `<think>` / `max_tokens` / `/v1/completions` guard fixes, all 7 self-contained release launch presets under [`presets/`](../presets/), and live GPU HTTP certification on RX 6800 (`gfx1030`) under the standing **`197 W / -75 mV`** power envelope.

---

## 1. `GossSampler` CPU Fast-Path (`D5-4`)

1. **Streaming Top-K & Exact Tail Pre-Filter ([`goss_sampler.hpp`](../frontend/include/goss_sampler.hpp)):**
   - Replaced the `O(V)` vector build + `std::nth_element` + `std::sort` in `GossSampler::compute_target_dist(...)` with:
     - **Finite `top_k < V`:** Streaming `top_k` min-heap (`cand_.reserve(K)`), eliminating `O(V)` sorting when `min_p = 0` (`Q-5`: `top_k=20, min_p=0`).
     - **Pure `top_p < 1.0` (`top_k = 0` or `top_k >= V`):** Sound tail pre-filter `pre_cut = nextafter(max_logit + temp * log((1 - top_p) / V), -inf)` with 4-band dropped-tail upper bound counters (`n0..n3`) and exact fallback pass on hairline distributions so candidate IDs and normalized probabilities match the full-sort reference bit-for-bit (`id_err = 0, max_prob_diff <= 1e-12`).
   - Added public `compute_distribution(...)` and `sample_with_dist(...)` methods on `GossSampler`, and removed the duplicated 82-line `sample_draft_with_q(...)` helper from [`goss2_server.cpp`](../frontend/src/goss2_server.cpp) in favor of a reusable `draft_sampler`.

2. **CPU Unit Tests & Real-Logits Microbenchmark ([`goss_sampler_test.cpp`](../tests/cpu/goss_sampler_test.cpp)):**
   - `goss-sampler-test` & `goss-sampler-test-san` (ASan+UBSan): **`28/28` checks PASS** across `V=135,400` and `V=248,320`, `top_k > V`, `top_k=0`, `min_p` above/below `pre_cut`, adversarial hairline fallback, tie-breaking, `NaN`/`Inf`/all-`NaN`, and `sample_with_dist()` seed determinism.
   - Real RX 6800 `[8, 135400]` `W8_ROW` logits (`--bench .../win1/ref_logits_8x135400.f32`):

| Regime (`V=135,400`) | Parity (`id_err`, `max_dp`) | Stock Ref (med / p95 ms) | Fast-Path (med / p95 ms) | Speedup |
|---|---:|---:|---:|---:|
| `stoch_default` (`T=0.7, k=40, min_p=0.05, top_p=0.95`) | `0`, `0.00e+00` | `0.154` / `0.192` | `0.139` / `0.175` | `1.11x` |
| `stoch_q5` (`T=1.0, k=20, min_p=0.0, top_p=0.95`) | `0`, `0.00e+00` | `2.060` / `2.178` | `0.305` / `0.332` | **`6.76x`** |
| `stoch_pure_topp` (`T=1.0, k=0, min_p=0.0, top_p=0.95`) | `0`, `0.00e+00` | `9.545` / `9.621` | `0.355` / `0.749` | **`26.92x`** |

---

## 2. Server Alignment, `<think>` / `max_tokens` Guards, & API Fixes

1. **MALL-DMTP Default `max_draft=3` ([`goss2_spec_compat.hpp`](../engine/include/goss2_spec_compat.hpp)):**
   - `resolve_speculative_plan(...)` now defaults narrow non-selector `MALL-DMTP` (`dmtp_narrow && !dmtp_has_selector`) to `eff_max_draft = 3` (`N=4`, `+10.8%` vs `N=8` per Branch 4 certification) while honoring explicit `--max-draft 1..7` overrides (`goss2-stage0-test` + `-san`: **`11,533/11,533 PASS`**).
2. **Tier A/B `goss-server` Defaults & Observability ([`goss2_server.cpp`](../frontend/src/goss2_server.cpp)):**
   - Default `--ub 512` (Tier B), `--trunk auto|nl4|w4` (`auto` probes `.goss` trunk format; explicit `--trunk nl4|w4` strictly rejects mismatches per Evidence Law #4), and `--reasoning-format split|raw` (default `split`).
   - `/health` now exposes `ub`, `prefill_a4`, `prefill_pv`, `prefill_flush`, `gpu_topk`, `gpu_prefill_topk`, `reasoning_format`, `default_reasoning_effort`, `default_thinking_budget`, and `default_max_tokens`.
3. **`<think>`, `max_tokens`, & Three-Tier API Fixes:**
   - `/v1/completions` rejects chat-only `thinking_budget` and `max_thinking_tokens` (alongside `reasoning_effort`, `tools`, `tool_choice`, `parallel_tool_calls`, `chat_template_kwargs`) with HTTP 400 `unsupported_parameter`, and keeps `thinking_enabled = false`, `thinking_budget = 0` so raw completions never inject `</think>`.
   - Chat requests with `thinking_enabled == false` default `thinking_budget` to `0` unless explicitly set, and respect `cfg.split_reasoning`.
   - `inject_think_close()` now appends delivered close tokens to `sam_`; speculative steps clamp draft width via `budget.room(...)` when `budget.active()`, auto-disable SAM when penalties are active (`sam_ok = use_sam_ && !penalty.active()`), and update `logits_` whenever `!keep_going` (fixing the `exhausted_mid` stale-`logits_` hole when `inject_think_close()` hits `max_tokens`).
   - Expanded [`goss_request_test.cpp`](../tests/cpu/goss_request_test.cpp) (`186/186 PASS`) to cover `GossReasoningSplitter` (`<think>`, direct reasoning, `force_close()`, truncated CoT, `enable_thinking=false`) and `GossThinkingBudget`.

---

## 3. Release Launch Presets & Pure-CPU `--dry-run` Matrix

Created [`presets/launch.sh`](../presets/launch.sh), 7 `.env` profiles (`a4-dflash`, `a4-mtp`, `mallard`, `vnext`, `oracle`, `nl4-precision`, `minimal`), and [`presets/README.md`](../presets/README.md) with zero hardcoded machine paths.

Pure-CPU `--dry-run` (`ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=`):

| Preset / Check | `ok` | `trunk(head)` | `ctx` | `pool` | `active` | `spec_mode` | `max_draft` | `prefill_pv` | Free VRAM (MiB) |
|---|---|---|---|---:|---:|---|---:|---|---:|
| `a4-dflash` | `true` | `w4(W4_G256)` | `163840` | `65536(auto)` | `16384` | `dflash2+sam` | `7` | `auto` | `444.09` |
| `a4-mtp` | `true` | `w4(W4_G256)` | `163840` | `90112(auto)` | `16384` | `mtp+sam` | `7` | `auto` | `389.83` |
| `mallard` | `true` | `w4(W4_G256)` | `131072` | `40960(fixed)` | `4096` | `dflash2+sam` | `7` | `auto` | `730.41` |
| `vnext` | `true` | `w4(W4_G256)` | `131072` | `40960(fixed)` | `16384` | `mall-dmtp+mtp+sam` | `3` | `auto` | `1677.84` |
| `oracle` | `true` | `w4(W8_ROW)` | `163840` | `81920(auto)` | `16384` | `none` | `7` | `fp32` | `468.08` |
| `nl4-precision` | `true` | `nl4(W8_ROW)` | `163840` | `73728(auto)` | `16384` | `mtp+sam` | `7` | `fp32` | `487.83` |
| `minimal` | `true` | `w4(W4_G256)` | `163840` | `94208(auto)` | `16384` | `sam` | `7` | `auto` | `478.93` |
| `vnext` (`CTX=262144 POOL=16384`) | `true` | `w4(W4_G256)` | `262144` | `16384(fixed)` | `16384` | `mall-dmtp+mtp+sam` | `3` | `auto` | `349.34` |
| `a4-dflash` (`BENCH_Q5=1`) | `true` | `w4(W4_G256)` | `163840` | `65536(auto)` | `16384` | `dflash2+sam` | `7` | `auto` | `444.09` |
| `a4-dflash` (`SPEED_ACTIVE8K=1`) | `true` | `w4(W4_G256)` | `163840` | `65536(auto)` | `8192` | `dflash2+sam` | `7` | `auto` | `444.09` |
| Auto-trunk (`nl4`, no `--trunk`) | `true` | `nl4(W8_ROW)` | `163840` | `86016(auto)` | `16384` | `none` | `7` | `auto` | `452.16` |
| Negative controls (`--trunk w4` on `nl4`, `--reasoning-format bogus`) | Rejected (`rc != 0`) | — | — | — | — | — | — | — | — |

---

## 4. GPU HTTP Contract & CPU Gate Receipts (`197 W / -75 mV`)

Executed inside an isolated GPU measurement session (`results/branch5_verify_20261207.log`, `results/branch5_clocks_20261207.csv`):

- **Server A (`./presets/launch.sh a4-dflash`, `PORT=18085`, `free_vram_mib=464.00`):**
  - [`tests/http/goss2_stage4_http.py`](../tests/http/goss2_stage4_http.py) (`--ctx 163840 --expect-draft`): **PASS** (`health/models/slots`, HTTP 400 `n=2`, `/v1/completions`, tools JSON & SSE, `cached_tokens`, tool history, buffered prefill cancellation & clean recovery in `0.39 s`).
  - [`tests/http/test_api_contract.py`](../tests/http/test_api_contract.py) (`--ctx 163840`): **PASS**:
    - `/health`, `/v1/models`, `/slots` schema & Branch 5 observability fields.
    - Tier 1 HTTP 400 rejections (`24` checks, incl. `/v1/completions` rejecting `thinking_budget`, `max_thinking_tokens`, `reasoning_effort`, `tools`).
    - Tier 2 clean accept (no `X-Goss-Ignored-Params`) + stochastic `Q-5` (`161.7 tok/s`, seed=42 exact replay) & `pure top-p` (`104.7 tok/s`, seed=42 exact replay).
    - Tier 3 warn-and-accept `X-Goss-Ignored-Params` verified on both JSON and SSE (`response_format, user, metadata, store, service_tier, verbosity`).
    - `<think>` / `max_tokens` / `/v1/completions` guards: `max_tokens=0` (`completion_tokens=0`, `finish_reason="length"`), `thinking_budget=16` buffered & SSE (zero raw `</think>` leakage, `thinking_budget_hit=true`), tight cap `thinking_budget=16, max_tokens=16` (`content=""`, truncated CoT in `reasoning_content`), followed by clean `/v1/completions` recovery (`thinking_tokens=0`).
  - Clean `SIGTERM` exit (`server_a_exit_rc=0`).
- **Server B (`REASONING_FORMAT=raw ./presets/launch.sh minimal`, `PORT=18086`, `free_vram_mib=500.00`):**
  - `/health` reports `reasoning_format="raw"`; `thinking_budget=16, max_tokens=48` returns `reasoning_content=""` and places `</think>` inside `message.content` (`thinking_budget_hit=true`), followed by clean `SIGTERM` (`server_b_exit_rc=0`).
- **Power, Clocks, & Hygiene:**
  - Telemetry (`62` samples @ `0.2 s`): `power1_cap=197000000` (`197 W / -75 mV`), `sclk_med=2320.0 MHz`, `sclk_max=2320 MHz`, `power_med=123.0 W`, `power_max=197.0 W`.
  - Post-run GPU memory check: `pre_gtt_bytes=19,849,216` -> `post_gtt_bytes=19,849,216` (`gtt_delta_bytes=0`), `mem_info_vram_used=17,276,928` (`0` delta), `0` strays.
- **CPU `make all` (`SCR=0` & Unit Tests):**
  - `185/185` kernels `SCR=0, VSpill=0, SSpill=0`; `goss2-stage0-test` & `-san` `11,533/11,533 PASS`; `goss-container-test` `66/66`; `goss-digest-test` `14/14`; `goss-request-test` `186/186`; `goss-tools-test` `42/42`; `goss-stream-test` `34/34`; `goss-penalty-test` `35/35`; `goss-sampler-test` & `-san` `28/28`; `goss-ledger-cli` PASS; `test_packers.py` `32/32`.

# Goss — local 27B LLM inference on one AMD RX 6800 (RDNA2, gfx1030, HIP/ROCm)

Goss is an experimental C++20 / HIP LLM inference engine, container packer suite, and OpenAI-compatible HTTP/SSE server for running 27B hybrid Gated DeltaNet + GQA models ([`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), a finetune of `Qwen/Qwen3.8-27B`, and [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B)) on a single AMD Radeon RX 6800 (`gfx1030`, RDNA2, `16 GiB` VRAM).

Everything a local-inference stack needs is built directly on HIP: `.goss` container loading, 4-bit `W4_G256` GPTQ and `NL4` weight formats, a paged `Q8/Q8` KV cache with Mean-Key descriptors, custom kernels using RDNA2 integer dot products (`sdot4` / `v_dot8` / `fdot2`), tokenizer, sampler, speculative decoding (`DFlash2`, native MTP, SAM) and the HTTP server. The quantization work is what makes a 27B hybrid-attention model fit in `16 GiB`; the kernel work is what keeps decode at the memory roofline (`~445 GB/s` sustained on this board) and prefill saturated.

> **Experimental research software:** Goss is specialized for a narrow hardware and model envelope and is not recommended for general daily use. For a production inference driver, use [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or [`vLLM`](https://github.com/vllm-project/vllm).

- **This repository — the Goss engine:** HIP kernels, `.goss` packers, evaluation harnesses and the OpenAI-compatible server.
- **Research corpus, methodology & data:** [`AgentAtelier/goss-research`](https://github.com/AgentAtelier/goss-research) (measurement methodology, portability-tagged findings, negative results, sanitized corpora).
- **Pre-packed GPTQ model bundle (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`W4_G256` GPTQ trunk + `W4_H1024` head + `DFlash2` drafter).
- **Citing Goss:** [`CITATION.cff`](CITATION.cff).

## Headline Results (one RX 6800, 16 GiB VRAM, `197 W` / `-75 mV`)

Reference envelope for every row: `197 W` cap + `-75 mV` (`sclk_med = 2320 MHz`), net `mem_info_gtt_used` delta `0 B` over the measured window, KV paged `Q8/Q8` + Mean-Key, `ctx = 163840` unless stated. These are single-lease measurements on one board, not an independent reproduction; throughput differences under `~3%` are unresolved ([`docs/BENCHMARKS.md` §1](docs/BENCHMARKS.md)).

### Throughput & memory

| Preset / pack (speculation) | Workload | `pool` / `active` | Throughput | VRAM headroom |
|---|---|---|---:|---:|
| **`a4-dflash`** — GPTQ `W4_G256` + `W4_H1024`, `DFlash2`+`SAM` | HTTP greedy decode, `256` tok, `812`-tok code prompt | `65536` / `16384` | **`90.5 tok/s`** (`τ=3.61`) | `464 MiB` free |
| **`a4-dflash`** (same pack) | HTTP greedy decode, `256` tok, `996`-tok prose prompt | `65536` / `16384` | **`89.9 tok/s`** (`τ=3.61`) | `464 MiB` free |
| **`a4-dflash`** (same pack) | HTTP greedy decode, `256` tok, `39,458`-tok prompt | `65536` / `16384` | **`75.9 tok/s`** (`τ=3.71`) | `464 MiB` free |
| **`a4-dflash`** (same pack) | 64K prefill, `corpus_ext_131k` | `65536` / `16384` | **`859.6 tok/s`** (`0 GiB` H2D) | — |
| **`vnext`** — GPTQ `W4` + MLA + `W8 o` | 126K prefill, `128K` needles | `40960` / `16384` | **`594.1 tok/s`** (`0 GiB` H2D) | `1,688 MiB` free |
| **`oracle`** — `W4` + `W8_ROW`, no speculation | HTTP greedy decode (reference baseline) | `81920` / `16384` | `28.0 / 28.0 / 25.8 tok/s` (`code` / `prose` / `39K`) | `488 MiB` free |

### Quality & retrieval (same packs, stated reference distributions)

| Preset / pack | Metric | Result |
|---|---|---:|
| **`a4-dflash`** (GPTQ) | 2K 3-domain KLD vs **BF16 teacher** (`code_2k`, `prose_2k`, `math_real_2k`) | **`0.0825`** mean, PPL `2.79` |
| **`a4-dflash`** (GPTQ) | 64K matched-tail KLD vs dense **`oracle`** (`corpus_ext_131k`) | **`0.0268`** (`Top-1 484/512`) |
| **`nl4-precision`** (`NL4` GPTQ + `W8_ROW`) | 2K 3-domain KLD vs **BF16 teacher** | **`0.0539`** mean, PPL `2.69` |
| **`nl4-precision`** (same pack) | 64K matched-tail KLD vs dense **`oracle`** | **`0.0175`** (`Top-1 483/512`) |
| **`a4-dflash`** (GPTQ) | Cloze needles, `64K` / `128K` populated | **`5/5` / `5/5`** |
| **`a4-dflash`** (GPTQ) | HellaSwag, `N=500`, item-paired | **`69.6%`** (`348/500`), Wilson 95% CI `[65.4%, 73.5%]` |
| **`nl4-precision`** | HellaSwag, `N=500` | **`71.2%`** (`356/500`) |
| **`a4-dflash`** *(earlier RTN 4-bit pack)* | HumanEval, `164` tasks | `161/164` (`98.2%`, `137.5 tok/s` mean); **not** rerun on the GPTQ pack |

- **Two KLD references:** the 2K rows score against exact BF16 teacher logits, the 64K rows against dense `oracle` logits; they are not interchangeable, and only the 2K column is an absolute quantization-error estimate.
- **Context, not allocation:** `vnext` is retrieval-validated through `128K` and allocation/HTTP-validated at `262K` (`358 MiB` free, `0 GiB` H2D), but quality is **not** measured at `262K`.
- **Zero-spill RDNA2 kernels:** `185/185` HIP kernels pass static HSACO verification (`SCR=0, VSpill=0, SSpill=0`) using split-TU compilation (`-mcumode` vs `WGP`).
- **GPU-free build & verification:** Compilation (using ROCm `hipcc`), unit/ASan suites, HSACO audits, and `--dry-run` VRAM ledger validation all run without an attached GPU.

### Third-party client measurement

Our own harness is one thing; a client we did not write is another. The published bundle timed with
`llamaperf-bench` **1.1.0**, unmodified, on its `standard-1` workload (`570`-token prose prompt, `256`
tokens, 1 warmup + 5 measured runs, one request at a time), still on this board at `197 W` / `-75 mV`:

| Arm (`/health` `spec_mode`) | Decode | Prompt | TTFT | `64K`-context decode |
|---|---:|---:|---:|---:|
| `minimal` preset, `SAM=0` (`none`) | **`30.7 tok/s`** | `704.7 tok/s` | `809 ms` | `27.9 tok/s` |
| `a4-dflash` (`dflash2+sam`, `τ=3.20`) | **`72.2 tok/s`** | `698.5 tok/s` | `816 ms` | `59.8 tok/s` |

Both arms loaded the same published trunk digest (`21a14dbd...`; `/health` reports
`model_payload_sha256 7bb8f64c...`), and their prefill rates agree to `1%` as a check that they did. Raw
client output, depth sweeps to `64K`, token-accounting probes, telemetry and the full conditions:
[`AgentAtelier/goss-research` → `data/llamaperf_20261208`](https://github.com/AgentAtelier/goss-research/tree/main/data/llamaperf_20261208).
These rows are **not** comparable to the tables above — `standard-1` runs at the shipped reasoning defaults,
so most of its `256` tokens are thinking tokens rather than answer text.

## Quick Verify, Download & Launch

### 1. GPU-free build and verification (requires ROCm compiler, no GPU)

```bash
pip install -r requirements.txt
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  make -j"$(nproc)" all release-check
```

### 2. Download and stage the pre-packed GPTQ model (`~15.1 GB`)

A clean git checkout contains no model weights. Fetch the four files from [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800), verify checksums, and place them in `models/`:

```bash
pip install -r requirements-eval.txt
hf download AgentAtelier/Qwen3.8-27b-rx6800 --local-dir ./goss-hf-bundle
(cd ./goss-hf-bundle && sha256sum -c SHA256SUMS.txt)

mkdir -p models/trunks models/drafters models/tokenizers
mv ./goss-hf-bundle/daisyrose-27b-w4h1024-p1g.goss models/trunks/
mv ./goss-hf-bundle/dflash2-qwen38-27b-w4g256-p1g.g2dm models/drafters/
mv ./goss-hf-bundle/daisyrose-27b-tokenizer.json \
   ./goss-hf-bundle/p1g-eu-token-remap-135400.bin models/tokenizers/
```

### 3. Dry-run and launch

```bash
# GPU-free preset validation (headers, drafter compatibility, 4-tier VRAM ledger)
./presets/launch.sh a4-dflash --dry-run

# Launch OpenAI-compatible HTTP server on RX 6800 (discover device index if multi-GPU)
./presets/launch.sh a4-dflash
```

## Terminology

| Term | Meaning |
|---|---|
| `P1G-EU` | Pruned 135,400-token vocabulary subset of DaisyRose-27B's 248,320-token vocabulary |
| `NL4` | 4-bit 16-entry non-uniform INT8 Lloyd-Max codebook weight format (`Nl4I8G256`) |
| `H1024` | 1,024-element Walsh-Hadamard rotation applied to `lm_head` before `W4_G256` quantization |
| `MALL` | AMD RDNA2 128 MiB Infinity Cache (Memory Attached Last-Level) |
| `SAM` | Suffix-automaton prompt/history n-gram draft matcher |
| `PV1` / `PV3` | GQA `P@V` precision modes: exact FP32 (`PV1`) vs power-of-2 tile-rescaled FP16 (`PV3`) |

## Documentation

| Page | Contents |
|---|---|
| [Quickstart](docs/QUICKSTART.md) | Tested versions, dependencies, GPU-free build, HF staging, packing, and API examples |
| [Build Options & Presets](docs/BUILD_OPTIONS.md) | 7-preset roster (`presets/`), Tier A/B/C options, CLI flags, and 4-tier VRAM ledger |
| [Benchmarks & Limitations](docs/BENCHMARKS.md) | Metric definitions, KLD, needles, prefill/decode, HTTP parity, downstream tasks, and limitations |
| [Hardware Tuning](docs/HARDWARE_TUNING.md) | RX 6800 reference profile, device discovery, undervolt safety, and GTT notes |
| [Negative Results](docs/NEGATIVE_RESULTS.md) | Rejected kernels, quantization schemes, speculation variants, and quarantined rulers |
| [Data & Provenance](docs/DATA_AND_PROVENANCE.md) | Pinned base models, zero-overlap audit, dataset provenance, and [`ARTIFACTS.json`](models/ARTIFACTS.json) |
| [Roadmap](docs/ROADMAP.md) | Historical branch-consolidation record (not required to build or run Goss) |
| Module Guides | [Presets](presets/README.md) · [Packers](packers/README.md) · [Eval Suite](eval/README.md) · [Models](models/README.md) · [Notices](NOTICE) |

## Acknowledgments

This project was built through iterative human–AI collaborative engineering and builds on open-source work from [`llama.cpp`](https://github.com/ggml-org/llama.cpp), AMD ROCm/HIP, the `Qwen` model family, [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), `GPTQ`, `DFlash2`, `FlashAttention`, `cpp-httplib`, and `nlohmann/json`. See [`NOTICE`](NOTICE) for full license and attribution details.

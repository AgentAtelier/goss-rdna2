# Goss

An experimental C++20 / HIP LLM inference engine, container packer suite, and OpenAI-compatible HTTP/SSE server for running 27B hybrid Gated DeltaNet + GQA models ([`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), a finetune of `Qwen/Qwen3.8-27B`, and [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B)) on a single AMD Radeon RX 6800 (`gfx1030`, 16 GiB RDNA2).

> **Experimental research software:** Goss is specialized for a narrow hardware and model envelope and is not recommended for general daily use. For a production inference driver, use [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or [`vLLM`](https://github.com/vllm-project/vllm).

- **Research Corpus, Methodology & Data:** [`AgentAtelier/goss-research`](https://github.com/AgentAtelier/goss-research)
- **Pre-Packed GPTQ Model Bundle (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`W4_G256` GPTQ trunk + `W4_H1024` head + `DFlash2` drafter)

## Headline Results (RX 6800, 16 GiB VRAM, `197 W / -75 mV`)

All metrics below measured with zero net GTT change (`mem_info_gtt_used` delta = `0 B` across the run window; see [Hardware Tuning](docs/HARDWARE_TUNING.md)).

| Configuration | Workload / Metric | Result | Notes |
|---|---|---:|---|
| **`a4-dflash`** (GPTQ W4 + `W4_H1024` + `DFlash2`) | Live HTTP decode (`code` / `prose` / `39K`) | **`90.5 / 89.9 / 75.9 tok/s`** | `pool=65536`, `464 MiB` free VRAM |
| **`a4-dflash`** (GPTQ W4 + `W4_H1024`) | 64K raw prefill | **`859.6 tok/s`** | `0 GiB` host-to-device paging |
| **`a4-dflash`** (GPTQ W4 + `W4_H1024`) | 2K BF16-teacher KLD / 64K KLD | **`0.0825` / `0.0268`** | `mean PPL 2.79`; `10/10` 64K+128K needles |
| **`a4-dflash`** (GPTQ W4 + `W4_H1024`) | HellaSwag (`N=500`, item-paired) | **`69.6%`** (`348/500`) | Wilson 95% CI `[65.4%, 73.5%]` |
| **`a4-dflash`** *(earlier RTN 4-bit pack)* | HumanEval (`164` tasks) | **`161/164` (`98.2%`)** | `137.5 tok/s` mean (`131.8` agg decode); not yet rerun on GPTQ pack |
| **`vnext`** (MLA + INT8 indexer) | `128K` retrieval-validated / `262K` operational HTTP | **`128K` (`5/5` needles) / `262K` HTTP** | `594.1 tok/s` 128K prefill (`1,688 MiB` free); `358 MiB` free @ `262K` (`0 GiB` H2D; quality not yet measured at `262K`) |
| **`nl4-precision`** (`NL4` GPTQ + `W8_ROW`) | 2K BF16-teacher KLD / HellaSwag (`N=500`) | **`0.0539` / `71.2%`** | `0.0175` 64K KLD; `356/500` HellaSwag |

- **Zero-spill RDNA2 kernels:** `185/185` HIP kernels pass static HSACO verification (`SCR=0, VSpill=0, SSpill=0`) using split-TU compilation (`-mcumode` vs `WGP`).
- **GPU-free build & verification:** Compilation (using ROCm `hipcc`), unit/ASan suites, HSACO audits, and `--dry-run` VRAM ledger validation all run without an attached GPU.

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

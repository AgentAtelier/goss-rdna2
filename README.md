# Goss

An experimental C++20 / HIP LLM inference engine, container packer suite, and OpenAI-compatible HTTP/SSE server specialized for running 27B hybrid Gated DeltaNet + GQA models (`DaisyRose-27B` / `Obit-Mallard-1.0-27B`) on a single AMD Radeon RX 6800 (`gfx1030`, 16 GiB RDNA2).

> **Research artifact — not recommended for daily use:** Goss is an empirical research engine built with sharp hardware-specific edges. It is **not recommended for daily use** unless you have strong GPU/systems experience or an AI coding assistant helping you. For a reliable daily driver, consider mature projects such as [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or [`vLLM`](https://github.com/vllm-project/vllm).

- **Research Corpus, Methodology & Raw Data:** [`AgentAtelier/goss-research`](https://github.com/AgentAtelier/goss-research) (transferable optimization methodology, portability tags, negative results, measurement pitfalls, and experimental data)
- **Pre-Packed Flagship Model (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`v0.5 + W4_H1024` v2 trunk + `DFlash2` drafter)

![Live HTTP decode throughput by workload](docs/figures/speculative_by_workload.svg)

## Key Highlights (RX 6800 Testbed @ `197 W / -75 mV`, `gtt_delta = 0 B`)

- **Zero-spill RDNA2 kernels:** `185/185` HIP kernels pass static HSACO verification (`SCR=0, VSpill=0, SSpill=0`) with explicit split-TU compilation (`-mcumode` vs `WGP`).
- **Flagship `a4-dflash` (`v0.5 + W4_H1024` v2):** `859.6 tok/s` 64K prefill (`0` H2D), `90.53 / 89.88 / 75.85 tok/s` live HTTP decode (`code` / `prose` / `d32k`), `0.0825` 2K KLD / `0.0268` 64K KLD, `10/10` 64K+128K needles, `161/164` (`98.17%`) HumanEval (`137.53 tok/s`).
- **Full-VRAM `128K`–`262K` MLA (`vnext` / `mallard`):** Distilled `.g2ml` MLA + INT8 indexer runs `128K` (`1688 MiB` free) and `262K` (`358 MiB` free) inside 16 GiB VRAM (`0 GiB` H2D, `5/5` 128K needles).
- **Zero-GPU verification:** CPU-only builds, unit/ASan suites, HSACO audits, and `--dry-run` VRAM ledger validation run without a GPU.

## Quick Verify & Launch

```bash
# 1. Pure-CPU build, unit + ASan suites, HSACO audit, and release check
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  make -j"$(nproc)" all release-check

# 2. Pure-CPU preset validation (headers, drafter compat, 4-tier VRAM ledger)
./presets/launch.sh a4-dflash --dry-run

# 3. Launch OpenAI-compatible HTTP server on RX 6800 (set ROCR_VISIBLE_DEVICES=1 if device 0 is display)
./presets/launch.sh a4-dflash
```

## Sub-Pages & Documentation

| Page | Contents |
|---|---|
| **[Quickstart](docs/QUICKSTART.md)** | Prerequisites, CPU build/verify, model packing, `--dry-run`, and `curl` examples |
| **[Build Options & Presets](docs/BUILD_OPTIONS.md)** | 7-build roster (`presets/`), Tier A/B/C options, CLI flags, and 4-tier VRAM ledger |
| **[Benchmarks & Plots](docs/BENCHMARKS.md)** | `197 W / -75 mV` KLD, needles, prefill/decode matrices, HTTP parity, HellaSwag, HumanEval, IFBench, GPQA |
| **[Hardware Tuning](docs/HARDWARE_TUNING.md)** | RX 6800 testbed envelope, multi-GPU isolation, and `-95 mV` silent-corruption warning |
| **[Negative Results](docs/NEGATIVE_RESULTS.md)** | Falsified kernels, quantization schemes, speculation variants, and quarantined benchmarks |
| **[Data & Provenance](docs/DATA_AND_PROVENANCE.md)** | Base models, zero-overlap verification ([`DATASET_MANIFEST.json`](docs/DATASET_MANIFEST.json)), [`ARTIFACTS.json`](models/ARTIFACTS.json) |
| **[Roadmap](docs/ROADMAP.md)** | Consolidation branches ([Branch 3](docs/BRANCH3_RUNTIME_AUDIT.md), [Branch 4](docs/BRANCH4_SPECULATION_AND_VNEXT.md), [Branch 5](docs/BRANCH5_FRONTEND_SERVER_AND_API.md), [Branch 6](docs/BRANCH6_EVAL_AND_CERTIFICATION.md)) |
| **Module Guides** | **[Presets](presets/README.md)** · **[Packers](packers/README.md)** · **[Eval Suite](eval/README.md)** · **[Models](models/README.md)** · **[Third-Party Notices](NOTICE)** |

## Acknowledgments

This project was made possible through extensive AI-assisted engineering and builds directly on ideas, formats, and open-source work from the broader community, including [`llama.cpp`](https://github.com/ggml-org/llama.cpp), AMD ROCm/HIP, the `Qwen` model family, [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), `GPTQ`, `DFlash2`, `FlashAttention`, `cpp-httplib`, and `nlohmann/json`. See [`NOTICE`](NOTICE) for full license and attribution details.

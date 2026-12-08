# Quickstart — GPU-free build, `.goss` weight staging and OpenAI-compatible serving

End-to-end guide to building Goss without a GPU, staging or packing `.goss` weights, dry-running the 4-tier VRAM ledger, and serving OpenAI-compatible HTTP/SSE endpoints on an AMD Radeon RX 6800 (`gfx1030`).

---

## 1. Prerequisites & Tested Environment

- **GPU (runtime & eval only):** AMD Radeon RX 6800 (`gfx1030`, 16 GiB VRAM). Building, unit/ASan suites, HSACO `SCR=0` audits, and `--dry-run` ledger checks require **no GPU**, though compiling HIP kernels still requires the ROCm compiler and libraries.
- **Host RAM:** `>= 32 GiB` DDR4 recommended (`13.5 GiB` default host budget covers FP16 `token_embd`, cold KV slabs, and 4 CoW GDN snapshots).
- **Tested toolchain & system versions:**
  - Linux kernel: `7.3.7-arch1-1`
  - ROCm / HIP: `ROCm 10.3.0a20261117` (`HIP 7.18.26456`, `AMD clang 24.0.0git`) — `hipcc`, `llvm-objcopy`, `clang-offload-bundler`, `llvm-readelf`
  - C++20 compiler: `g++ 16.2.1`, `make`, `libpcre2-8` / `libpcre2-dev`
  - Python: `Python 3.14.10` (`requirements.txt` for core/packers, `requirements-eval.txt` for eval/HF downloads, `requirements-calib.txt` for calibration)

```bash
# Install core CPU packer/utility dependencies
pip install -r requirements.txt

# Install evaluation & Hugging Face download dependencies (optional)
pip install -r requirements-eval.txt
```

---

## 2. GPU-Free Build, Test & Verification (ROCm Compiler Required)

If ROCm is not installed at `/opt/rocm`, pass `ROCM_PATH=/path/to/rocm` or create a gitignored `config.local.mk`:

```makefile
ROCM_PATH := /path/to/rocm
```

Build the server, CLI tools, eval binaries, run all CPU + ASan/UBSan test suites, audit all `185` `gfx1030` HSACO kernels (`SCR=0, VSpill=0, SSpill=0`), and run the release hygiene check with no GPU visible:

```bash
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  make -j"$(nproc)" all release-check
```

Individual targets:

- `make server` — builds `bin/goss-server`
- `make tools` — builds `bin/goss-ledger-cli` and `bin/goss-verify`
- `make eval` — builds `bin/goss-eval` and `bin/goss-bench-eval`
- `make check` — runs all 10 C++/ASan unit test binaries, `goss-ledger-cli`, `tests/cpu/test_packers.py`, and `tests/cpu/test_eval_suite.py`
- `make audit` — audits all 7 compiled kernel `.o` files (`185/185` kernels)
- `make release-check` — verifies public hygiene, markdown links, packer CLI, and `185/185` HSACO status inside the linked `bin/goss-*` binaries

---

## 3. Staging or Packing Model Packs

A clean git checkout contains **no** model weights (`models/` only tracks `README.md` and `ARTIFACTS.json`).

### Option A: Download & Stage the Pre-Packed GPTQ Flagship Bundle (Recommended)

Fetch the 4 verified `a4-dflash` files (`v0.5` GPTQ `W4_G256` trunk + rotated `W4_H1024` `lm_head` + `DFlash2` drafter + tokenizer + vocabulary remap, `~15.1 GB`) from [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800):

```bash
pip install -r requirements-eval.txt
hf download AgentAtelier/Qwen3.8-27b-rx6800 --local-dir ./goss-hf-bundle
(cd ./goss-hf-bundle && sha256sum -c SHA256SUMS.txt)

mkdir -p models/trunks models/drafters models/tokenizers
mv ./goss-hf-bundle/daisyrose-27b-w4h1024-p1g.goss models/trunks/
mv ./goss-hf-bundle/dflash2-qwen38-27b-w4g256-p1g.g2dm models/drafters/
mv ./goss-hf-bundle/daisyrose-27b-tokenizer.json \
   ./goss-hf-bundle/p1g-eu-token-remap-135400.bin models/tokenizers/

./bin/goss-verify models/trunks/daisyrose-27b-w4h1024-p1g.goss --full-sha256
```

### Option B: Pack an RTN Trunk from BF16 Safetensors

`packers/pack_cli.py trunk` produces an **RTN** (round-to-nearest) `SymW4G256` trunk and defaults to a `W8_ROW` `lm_head` (`--head-tier w8_row`). To produce a rotated `W4_H1024` head instead, pass `--head-tier w4_g256 --head-h1024` and write to a distinct filename so it is never confused with the GPTQ-calibrated flagship file:

```bash
python3 packers/pack_cli.py trunk \
  --src /path/to/DaisyRose-27B \
  --head-tier w4_g256 \
  --head-h1024 \
  --out models/trunks/daisyrose-27b-rtn-w4h1024-p1g.goss

./bin/goss-verify models/trunks/daisyrose-27b-rtn-w4h1024-p1g.goss --full-sha256
```

*(GPU-calibrated GPTQ trunks use `packers/pack_cli.py nl4-calibrate` or `packers/pack_cli.py splice-head`; see [`packers/README.md`](../packers/README.md) and [`models/README.md`](../models/README.md).)*

---

## 4. GPU-Free `--dry-run` Preflight

Validate container headers, trunk encoding (`w4` vs `nl4`), speculative drafter compatibility, and exact 4-tier VRAM allocation before touching a GPU:

```bash
./presets/launch.sh --list
./presets/launch.sh a4-dflash --dry-run
```

---

## 5. Launching the HTTP Server

On single-GPU systems, `ROCR_VISIBLE_DEVICES` can be left unset. On multi-GPU systems, discover which device index is your RX 6800 (`rocm-smi`, `rocminfo`, or `/sys/bus/pci/devices/*/device` == `0x73bf`) and set `ROCR_VISIBLE_DEVICES=<idx>` while keeping `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and `HSA_OVERRIDE_GFX_VERSION` unset (`presets/launch.sh` preserves `ROCR_VISIBLE_DEVICES` and unsets the other three).

> **Network & Authentication Note:** `bin/goss-server` binds `127.0.0.1:8080` by default and provides **no built-in authentication, TLS, or rate limiting**. Do not expose `--host 0.0.0.0` on an untrusted network without an authenticating reverse proxy in front of it.

```bash
# General-purpose throughput preset (reference testbed used 197 W / -75 mV; see HARDWARE_TUNING.md)
./presets/launch.sh a4-dflash

# Check readiness & active configuration
curl -s http://127.0.0.1:8080/health | python3 -m json.tool
```

### Example API Requests

**Chat completion with split reasoning & thinking budget:**

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "daisyrose-27b",
    "messages": [{"role": "user", "content": "Write a C++20 binary search function."}],
    "reasoning_effort": "medium",
    "thinking_budget": 1024,
    "max_tokens": 2048,
    "temperature": 0.0
  }' | python3 -m json.tool
```

**Raw text completion (`/v1/completions`):**

```bash
curl -s http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "daisyrose-27b",
    "prompt": "int gcd(int a, int b) {",
    "max_tokens": 64,
    "temperature": 0.0
  }' | python3 -m json.tool
```

**Live HTTP contract verification:**

```bash
python3 tests/http/goss2_stage4_http.py http://127.0.0.1:8080 --ctx 163840 --expect-draft --short
python3 tests/http/test_api_contract.py --url http://127.0.0.1:8080 --ctx 163840
```

See [`BUILD_OPTIONS.md`](BUILD_OPTIONS.md) for all 7 presets and CLI flags, [`BENCHMARKS.md`](BENCHMARKS.md) for measured numbers, and [`HARDWARE_TUNING.md`](HARDWARE_TUNING.md) for RX 6800 power/undervolt guidance.

# Quickstart

End-to-end guide to building Goss, running the CPU + HSACO verification gates, staging or packing `.goss` weights, dry-running the 4-tier VRAM ledger, and serving OpenAI-compatible HTTP/SSE endpoints on an AMD Radeon RX 6800 (`gfx1030`).

---

## 1. Prerequisites

- **GPU (runtime & eval only):** AMD Radeon RX 6800 (`gfx1030`, 16 GiB VRAM). Building, CPU unit tests, ASan/UBSan checks, HSACO `SCR=0` audits, and `--dry-run` ledger checks require **no GPU**.
- **Host RAM:** `>= 32 GiB` DDR4 recommended (`13.5 GiB` default host budget covers FP16 `token_embd`, cold KV slabs, and 4 CoW GDN snapshots).
- **Toolchain & system libs:**
  - ROCm / HIP compiler (`hipcc`, `llvm-objcopy`, `clang-offload-bundler`, `llvm-readelf`)
  - C++20 compiler (`g++`), `make`
  - PCRE2 (`libpcre2-8` / `libpcre2-dev`)
  - Python 3 + `numpy` (and optional `safetensors`, `torch` ROCm only for `nl4-calibrate`)

---

## 2. Build, Test & Verify (CPU-Only)

If ROCm is not installed at `/opt/rocm`, pass `ROCM_PATH=/path/to/rocm` or create a gitignored `config.local.mk`:

```makefile
ROCM_PATH := /opt/rocm
```

Build the server, CLI tools, eval binaries, run all CPU + ASan/UBSan test suites, audit all `185` `gfx1030` HSACO kernels (`SCR=0, VSpill=0, SSpill=0`), and run the release hygiene check:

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

## 3. Preparing & Verifying Model Packs

Model weights are not tracked in git. Place or pack artifacts according to [`models/ARTIFACTS.json`](../models/ARTIFACTS.json) and [`models/README.md`](../models/README.md):

1. **Pack from Hugging Face safetensors** (see [`packers/README.md`](../packers/README.md)):
   ```bash
   python3 packers/pack_cli.py --help
   python3 packers/pack_cli.py trunk --src /path/to/DaisyRose-27B --out models/trunks/daisyrose-27b-w4h1024-p1g.goss
   ```
2. **Verify container structure & full payload SHA-256:**
   ```bash
   ./bin/goss-verify models/trunks/daisyrose-27b-w4h1024-p1g.goss --full-sha256
   ```
3. **Optional head splice (e.g. `v0.5` trunk + `W4_H1024` head -> `.goss` v2):**
   ```bash
   python3 packers/pack_cli.py splice-head \
     --trunk models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss \
     --head /path/to/w4h1024-head-source.goss \
     --out models/trunks/daisyrose-27b-w4h1024-p1g.goss
   ```

---

## 4. Pure-CPU `--dry-run` Preflight

Before touching a GPU, validate container headers, trunk encoding (`w4` vs `nl4`), speculative drafter compatibility, and exact 4-tier VRAM allocation:

```bash
./presets/launch.sh --list
./presets/launch.sh a4-dflash --dry-run
CTX=262144 POOL=16384 ./presets/launch.sh vnext --dry-run
```

---

## 5. Launching the HTTP Server

On single-GPU systems, `ROCR_VISIBLE_DEVICES` can be left unset. On systems with a separate display GPU on device `0`, pin the RX 6800 explicitly with `ROCR_VISIBLE_DEVICES=1` and keep `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and `HSA_OVERRIDE_GFX_VERSION` unset (`presets/launch.sh` preserves `ROCR_VISIBLE_DEVICES` when set and unsets the other three).

```bash
# Primary daily / code throughput build (our testbed used 197 W / -75 mV; see HARDWARE_TUNING.md)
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

See [`BUILD_OPTIONS.md`](BUILD_OPTIONS.md) for all 7 presets and CLI flags, [`BENCHMARKS.md`](BENCHMARKS.md) for certified numbers, and [`HARDWARE_TUNING.md`](HARDWARE_TUNING.md) for RX 6800 power/undervolt guidance.

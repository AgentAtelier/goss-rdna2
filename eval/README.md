# Evaluation & Certification Suite

Unified, self-contained evaluation and single-envelope certification suite for `goss` (`gfx1030`).

## C++/HIP Binaries (`Makefile` `eval` target)

- **`bin/goss-eval`** ([`src/goss_eval.cpp`](src/goss_eval.cpp)):
  - `--dry-run`: pure-CPU container probe (`--trunk auto|w4|nl4`), retired-ruler quarantine check, and 4-tier VRAM ledger validation.
  - `--kld-2k --domain NAME:CSV:TEACHER_F32 [...]`: 2K BF16-teacher KLD/PPL/Top-1 evaluation (supports `--neg-ctrl` for all-zero logit + 1-token mutation checks).
  - `--longctx-kld --corpus CSV --tranche N --match-tail M --score-len S [--dump-logits F32 | --ref-logits F32]`: matched-tail long-context KLD/PPL & paging telemetry.
  - `--needles [--needle-64k CSV] [--needle-128k CSV]`: 5-depth 64K/128K passkey cloze probes (supports `--neg-ctrl`).
  - `--bench-speed --corpus CSV [--tranches 4096,16384,65536] [--decode-ns 1,4,8] [--steps 16]`: prefill and `N=1..8` decode throughput matrix.
- **`bin/goss-bench-eval`** ([`src/goss_bench_eval.cpp`](src/goss_bench_eval.cpp)):
  - `--build-hellaswag`: pure-CPU P1G-EU case builder from `hellaswag_val_full.txt`.
  - `--cases CSV [--self-check]`: HellaSwag continuation log-likelihood scorer with batched-vs-sequential `--self-check` parity guard (`< 1e-3`).

## Python Harnesses (`eval/scripts/`)

- [`scripts/telemetry.py`](scripts/telemetry.py): `0.2 s` RX 6800 hwmon/sysfs logger (`sclk`, `power_w`, `power_cap_w`, `temp_edge_c`, `temp_junction_c`, `vram_used_bytes`, `gtt_used_bytes`) and `--summarize`.
- [`scripts/eval_stats.py`](scripts/eval_stats.py): Wilson 95% CI, exact two-sided McNemar, paired bootstrap CI, strict `require_key`, and retired-ruler quarantine guard (`tools/audit_datasets.py`).
- [`scripts/run_hellaswag.py`](scripts/run_hellaswag.py): end-to-end HellaSwag builder, scorer, and paired McNemar comparator.
- [`scripts/run_http_throughput.py`](scripts/run_http_throughput.py): fixed-prompt greedy HTTP throughput + SHA-256 parity bench with optional telemetry CSV `tok/W` join.
- [`scripts/run_humaneval.py`](scripts/run_humaneval.py): HumanEval (`164` tasks) HTTP runner and `--check-only` fixture gate. Executes model-generated Python via `subprocess.run(["python3", "-I", "-"])` in a temporary directory with a timeout and best-effort POSIX `rlimit`s — **not** an OS, filesystem, or network sandbox. Requires `--allow-unsafe-code-exec` (or `GOSS_ALLOW_UNSAFE_CODE_EXEC=1`); run inside an isolated container or VM. Validates `run_manifest.json` before `--resume`.
- [`scripts/run_ifbench.py`](scripts/run_ifbench.py): IFBench (`300` prompts) HTTP runner + official `allenai/IFBench` verifier (`--ifbench-dir` or `IFBENCH_DIR`), with `run_manifest.json` `--resume` identity checks.
- [`scripts/run_gpqa_diamond.py`](scripts/run_gpqa_diamond.py): GPQA Diamond (`fingertap/GPQA-Diamond`, `test` split, `198` questions, pre-formatted A–D derivative of `Idavidrein/gpqa`) HTTP runner, tightened answer extractor with fallback-tier reporting, `run_manifest.json` `--resume` checks, and `--check-only` gate.

## GPU-Free Unit Gate

Run with zero GPUs visible:

```bash
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= make all -j$(nproc)
```

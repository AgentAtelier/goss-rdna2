# Data, Calibration, Evaluation Corpora & Provenance

Canonical inventory and provenance rules for all calibration sets, evaluation corpora, and quarantined reference benchmarks. Machine-readable SHA-256 experiment records and 16-gram overlap verification live in [DATASET_MANIFEST.json](DATASET_MANIFEST.json).

---

## 1. Base Model & Drafter Provenance

| Artifact | Source Identifier / Format | Role |
|---|---|---|
| `DaisyRose-27B-BF16` | BF16 safetensors (64L hybrid: 48 Gated DeltaNet + 16 GQA, 248,320 orig vocab -> 135,400 P1G-EU slice) | Base trunk (`a4-dflash`, `a4-mtp`, `vnext`, `oracle`, `nl4-precision`, `minimal`) + native `mtp.*`; `a4-dflash`/`a4-mtp`/`vnext`/`minimal` ship the promoted `v0.5 + W4_H1024` v2 splice (`models/trunks/daisyrose-27b-w4h1024-p1g.goss`, SHA-256 `21a14dbd...`) built via [`packers/splice_goss_head.py`](../packers/splice_goss_head.py); see [`models/ARTIFACTS.json`](../models/ARTIFACTS.json) |
| `Obit-Mallard-1.0-27B` | BF16 safetensors (distilled MLA + FP8/INT8 indexer on 16 GQA layers) | `mallard` trunk + `.g2ml` + `W8` `o_proj` sidecar |
| `Qwen3.8-27B-DMTP` | HF BF16 (`Piggy12/Qwen3.8-27B-DMTP`) | `DMTP` speculative drafter (`.g2dm`) |
| `dflash-Qwen3.8-27B-Q4_0-P1G-EU.gguf` | P1G-EU quantized GGUF | `DFlash2` speculative drafter (`.g2dm`) |

---

## 2. Active Calibration & Evaluation Corpora (Zero Overlap Verified)

`tools/audit_datasets.py` verifies **0 shared 16-grams** between every active calibration dataset (`calib_md_32x2048`, `calib_tokens_32x2048`) and every active KLD/PPL evaluation corpus (`corpus_ext_131k`, `code_2k`, `prose_2k`, `math_real_2k`).

| ID | Role | Tokens | Scoring / Usage Rule |
|---|---|---|---|
| `calib_md_32x2048` | Calibration | 65,536 (32 x 2048) | 30 train seqs + 2 held-out guard seqs (`nosq` vs `sq05`); used for `NL4` 64L GPTQ |
| `calib_tokens_32x2048` | Calibration | 65,536 (32 x 2048) | v0.5 `W4` GPTQ calibration |
| `corpus_ext_131k` | Eval (KLD/PPL) | 131,072 | External alternating Code/Prose; always use `--match-tail 128000 --score-len 512` |
| `code_2k` | Eval (KLD/PPL) | 2,048 | 2K code gate (score last 1,024 tokens) |
| `prose_2k` | Eval (KLD/PPL) | 2,048 | 2K prose gate (score last 1,024 tokens) |
| `math_real_2k` | Eval (KLD/PPL) | 2,048 | 2K math gate (score last 1,024 tokens) |
| `hellaswag_val_full` | Eval (Task) | 10,042 items | Full HellaSwag validation log-likelihood |
| `if_holdout` | Eval (Task) | JSONL | Instruction-following holdout |
| `humaneval` | Eval (Task) | 164 tasks | Code generation pass@1 (`eval/scripts/run_humaneval.py`) |
| `ifbench` | Eval (Task) | 300 prompts | Verifiable instruction following (`eval/scripts/run_ifbench.py`) |
| `gpqa_diamond` | Eval (Task) | 198 questions | Graduate-level science MCQ (`eval/scripts/run_gpqa_diamond.py`) |
| `needle_27k`, `needle_64k`, `needle_128k` | Eval (Retrieval) | 27K / 64K / 128K | **Retrieval accuracy only** — never used for KLD/PPL ranking |

---

## 3. Quarantined / Retired Benchmarks (Do Not Re-Open)

The following datasets and metrics are permanently quarantined in `tools/audit_datasets.py` (`is_quarantined_ruler()`):

- **`needle_128k` as KLD/PPL benchmark:** Fails precision-monotonicity; restricted strictly to retrieval accuracy.
- **`json_real_2k` & `json_tool_2k`:** Fail teacher-lowest and precision-monotonicity gates.
- **`math_cot_2k`:** Retired synthetic CoT domain; replaced by `math_real_2k`.
- **`calib_tokens_v06_64x512`:** `512`-token sequences corrupt Gated DeltaNet `ssm_beta_alpha` and `ssm_out` Hessians; calibration requires `seq_len >= 2048`.
- **`code24` (`code_holdout`):** Retired unreproducible 24-task code holdout (use HumanEval / IFBench).
- **`corpus_ids_65536` (`corpus_64k_v1`):** Superseded by `corpus_ext_131k_ids.csv`.
- **Cross-rung single-window dense PPL:** Non-comparable across prefix lengths; use matched-tail scoring (`--match-tail 128000 --score-len 512`).

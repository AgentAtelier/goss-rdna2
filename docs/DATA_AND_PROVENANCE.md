# Data & Provenance — calibration/evaluation corpora, licensing and the zero-overlap audit

Canonical inventory and provenance rules for all calibration sets, evaluation corpora, and quarantined reference benchmarks. Machine-readable SHA-256 experiment records and 16-gram overlap verification live in [DATASET_MANIFEST.json](DATASET_MANIFEST.json).

---

## 1. Base Model & Drafter Provenance

| Artifact | Source Identifier / Revision | Role |
|---|---|---|
| `DaisyRose-27B-BF16` | [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B) @ `64a4ec665091bb0c1931babce4e97e686eef3c5c` (Apache-2.0, finetune of `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, 248,320 orig vocab -> 135,400 P1G-EU slice) | Base trunk (`a4-dflash`, `a4-mtp`, `vnext`, `oracle`, `nl4-precision`, `minimal`) + native `mtp.*`; `a4-dflash` flagship ships `v0.5` GPTQ + `W4_H1024` (`models/trunks/daisyrose-27b-w4h1024-p1g.goss`, SHA-256 `21a14dbd...`); see [`models/ARTIFACTS.json`](../models/ARTIFACTS.json) |
| `Obit-Mallard-1.0-27B` | [`obitresearch/Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B) BF16 safetensors (distilled MLA + FP8/INT8 indexer on 16 GQA layers) | `mallard` trunk + `.g2ml` + `W8` `o_proj` sidecar |
| `Qwen3.8-27B-DMTP` | `Piggy12/Qwen3.8-27B-DMTP` (HF BF16) | `DMTP` speculative drafter (`.g2dm`) |
| `dflash-Qwen3.8-27B-Q4_0-P1G-EU.gguf` | Local P1G-EU quantized GGUF (closest identified public upstream: [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) @ `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` and [`z-lab/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) @ `2d9571f8ce46e151f61c6499c99dee6079e1d610`) | `DFlash2` speculative drafter (`.g2dm`) |

---

## 2. Active Calibration & Evaluation Corpora (Zero Overlap Verified)

`tools/audit_datasets.py` verifies **0 shared 16-grams** between available calibration datasets (`calib_md_32x2048`, `calib_tokens_32x2048`) and available KLD/PPL evaluation corpora (`corpus_ext_131k`, `code_2k`, `prose_2k`, `math_real_2k`). This verifies non-overlap between our calibration and evaluation files, not absence of base-model pretraining contamination. Pass `--research-root /path/to/goss-research` to audit published corpora from [`AgentAtelier/goss-research`](https://github.com/AgentAtelier/goss-research).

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
| `gpqa_diamond` | Eval (Task) | 198 questions | `fingertap/GPQA-Diamond` (`test` split, pre-formatted A–D derivative of `Idavidrein/gpqa`) via [`eval/scripts/run_gpqa_diamond.py`](../eval/scripts/run_gpqa_diamond.py) |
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

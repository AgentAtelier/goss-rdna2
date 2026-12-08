# Models Layout & Artifact Manifest

A clean git checkout contains **no** model weights (`models/` only tracks `README.md` and `ARTIFACTS.json`). Place downloaded or packed files in this layout:

```
models/
├── ARTIFACTS.json       # Historical local certification SHA-256 manifest
├── README.md
├── trunks/              # Trunk .goss containers (W4_H1024, NL4)
├── sidecars/            # Mallard MLA (.g2ml) and W8_ROW GQA sidecars (.bin)
├── drafters/            # DFlash2/DMTP (.g2dm), Native MTP (.g2mt), MALL drafter (.g2md)
└── tokenizers/          # Tokenizer JSONs + standalone p1g-eu-token-remap-135400.bin
```

## Download & Stage Flagship `a4-dflash` Bundle (Hugging Face)

The 4 runtime files for `a4-dflash` (`v0.5` GPTQ `W4_G256` trunk + rotated `W4_H1024` head + `DFlash2` drafter + tokenizer + P1G-EU remap, `~15.1 GB`) are hosted at [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800):

```bash
pip install -r requirements-eval.txt
hf download AgentAtelier/Qwen3.8-27b-rx6800 --local-dir /tmp/goss-hf-bundle
(cd /tmp/goss-hf-bundle && sha256sum -c SHA256SUMS.txt)

mkdir -p models/trunks models/drafters models/tokenizers
mv /tmp/goss-hf-bundle/daisyrose-27b-w4h1024-p1g.goss models/trunks/
mv /tmp/goss-hf-bundle/dflash2-qwen38-27b-w4g256-p1g.g2dm models/drafters/
mv /tmp/goss-hf-bundle/daisyrose-27b-tokenizer.json \
   /tmp/goss-hf-bundle/p1g-eu-token-remap-135400.bin models/tokenizers/

./bin/goss-verify models/trunks/daisyrose-27b-w4h1024-p1g.goss --full-sha256
```

## Historical Certification Workspace Manifest (`17/17` Local Artifacts)

[ARTIFACTS.json](ARTIFACTS.json) records the SHA-256 digests and `"status": "present"` entries from the **author's local certification workspace** across all 7 presets (`a4-dflash`, `a4-mtp`, `mallard`, `vnext`, `oracle`, `nl4-precision`, `minimal`). Those 17 files are **not** present in a fresh git clone; only the 4 `a4-dflash` artifacts are published on Hugging Face.

To populate `models/` from a local workspace checkout using `tools/stage_models.py`:

```bash
python3 tools/stage_models.py \
  --experiments-root /path/to/experiments \
  --downloads-root /path/to/downloads \
  --verify-bin bin/goss-verify \
  --out models/ARTIFACTS.json
```

### Rebuilding Optional / Calibrated Trunks

1. **Streaming head splice (GPU-free, e.g. `v0.5` trunk + `W4_H1024` head -> `.goss` v2):**

```bash
python3 packers/pack_cli.py splice-head \
  --trunk models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss \
  --head /path/to/daisyrose-27b-w4h1024-v0.goss \
  --out models/trunks/daisyrose-27b-w4h1024-p1g.goss
./bin/goss-verify models/trunks/daisyrose-27b-w4h1024-p1g.goss --full-sha256
```

2. **`nl4-precision` 64-layer GPTQ trunk (requires ROCm PyTorch + one GPU window):**

```bash
python3 packers/pack_cli.py nl4-calibrate \
  --bf16-dir /path/to/downloads/DaisyRose-27B-BF16 \
  --base-goss models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss \
  --calib-bin /path/to/calib_md_32x2048.bin \
  --out-dir models/trunks/nl4_build \
  --skip-eval
```

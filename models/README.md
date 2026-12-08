# Models Layout & Artifact Manifest

Canonical local layout for all runtime model packs (gitignored binaries/symlinks; only `README.md` and `ARTIFACTS.json` are tracked in git):

```
models/
├── ARTIFACTS.json       # SHA-256 manifest, format versions, and roster mapping
├── README.md
├── trunks/              # Trunk .goss containers (W4_H1024, NL4)
├── sidecars/            # Mallard MLA (.g2ml) and W8_ROW GQA sidecars (.bin)
├── drafters/            # DFlash2/DMTP (.g2dm), Native MTP (.g2mt), MALL drafter (.g2md)
└── tokenizers/          # Tokenizer JSONs + standalone p1g-eu-token-remap-135400.bin
```

## Staging & Verification

Populate symlinks from an existing workspace checkout (zero copying/mutation of source packs), extract the standalone P1G-EU `token_remap`, run `bin/goss-verify` on every `.goss` trunk, and regenerate `models/ARTIFACTS.json`:

```bash
python3 tools/stage_models.py \
  --experiments-root /path/to/experiments \
  --downloads-root /path/to/downloads \
  --verify-bin bin/goss-verify \
  --out models/ARTIFACTS.json
```

## Artifact Status (`17/17` Present)

All 17 runtime artifacts across the 7 release presets (`a4-dflash`, `a4-mtp`, `mallard`, `vnext`, `oracle`, `nl4-precision`, `minimal`) are recorded in [ARTIFACTS.json](ARTIFACTS.json) (`"status": "present"`).

### Rebuilding Optional / Promoted Trunks

1. **Promoted `v0.5 + W4_H1024` v2 trunk (CPU-only streaming splice):**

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

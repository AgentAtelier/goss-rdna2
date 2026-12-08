# Packers & Container Formats

Unified container packers, standalone `token_remap` utilities, and the C++20 `bin/goss-verify` structural & numerical verifier.

## Container Format Versions (`.goss`)

- **`.goss` v1 (`GOSS_VERSION=1`, legacy `SF1\0` supported):**
  - 4,096 B header (`trunk_encoding` field at offset 108 is `0` / unspecified), 128 B descriptors, 256 B-aligned `uint32_t token_remap[vocab_size]`, and strict SoA data-then-scales payload.
  - Because `SymW4G256` and `Nl4I8G256` both store `tier=W4_G256` (`1`), v1 files are disambiguated at load time by `engine/include/goss2_trunk_probe.hpp` (nibble histogram on the first `blk.*` `W4_G256` tensor).
- **`.goss` v2 (`GOSS_VERSION=2`, default for all new packs):**
  - Preserves exact v1 header layout for offsets `0..144`. Current `goss` loaders (`engine/src/goss_loader.cpp`, `include/goss/goss_validate.h`) read both v1 and v2 containers, while older v1-only loaders that check `header.version == 1` or ignore bytes `[144..200)` cannot parse v2-only metadata.
  - Sets `header.trunk_encoding` explicitly (`1 = SymW4G256`, `2 = Nl4I8G256`) and marks `blk.*` `W4_G256` descriptors with `GOSS_FLAG_INT4_FULL_RANGE` (`1<<5`) or `GOSS_FLAG_NL4_LLOYD_I8` (`1<<6`).
  - Records `rope_dim`, `rope_theta`, `rms_norm_eps`, `quant_group_size` (`256`), `head_tier`, `head_flags`, and optional `payload_sha256` in header bytes `[144..200)`.
  - `goss_validate.h` and `goss2_trunk_probe.hpp` enforce v2 header/descriptor consistency and reject any v2 container whose nibble histogram disagrees with `header.trunk_encoding`.

## Unified Packer CLI (`packers/pack_cli.py`)

All CPU packers run strictly on CPU (`numpy` + stdlib; zero `torch` required except `mall-drafter` `.pt` loading and `nl4-calibrate` GPU GPTQ):

| Subcommand | Script | Output |
|---|---|---|
| `trunk` | `packers/goss_pack.py` | `.goss` v1/v2 `SymW4G256` trunk |
| `mallard` | `packers/pack_mallard.py` | `.goss` trunk + `.g2ml` MLA + optional `G2W8` `o_proj` sidecar |
| `dmtp` | `packers/pack_dmtp.py` | `.g2dm` DFlash2 / DMTP drafter |
| `native-mtp` | `packers/pack_native_mtp.py` | `.g2mt` NL4 Native MTP drafter |
| `w8-gqa-sidecar` | `packers/pack_w8_gqa_sidecar.py` | `G2W8` `W8_ROW` GQA `k/v/o` sidecar |
| `mall-drafter` | `packers/pack_mall_drafter.py` | `.g2md` MALL-resident Nano-EAGLE3 drafter |
| `nl4-calibrate` | `packers/calibrate_pack_nl4.py` | `.goss` v1/v2 `Nl4I8G256` GPTQ trunk (requires ROCm PyTorch) |
| `remap` | `packers/token_remap.py` | Standalone `uint32_t token_remap[V]` table |
| `splice-head` | `packers/splice_goss_head.py` | Streaming CPU-only `.goss` v2 trunk + `output.weight` splicer |

## Standalone `token_remap`

`models/tokenizers/p1g-eu-token-remap-135400.bin` (`541,600` B, SHA-256 `61a9fb09...`) decouples the 135,400-token P1G-EU vocabulary slice table from the 14 GiB `.goss` container. `goss_pack.py`, `pack_mallard.py`, and `pack_dmtp.py` accept `--remap-file` (and default to the staged binary when present), with `--remap-goss` / `--gguf-vocab` available as fallbacks.

## Verification (`bin/goss-verify`)

```bash
make tools
./bin/goss-verify <model.goss> [--full-sha256] [--emit-manifest out.json] [--bf16-dir <dir>]
```

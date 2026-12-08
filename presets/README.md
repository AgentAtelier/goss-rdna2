# Launch Presets

Named launch presets for the 7 release build roster profiles (`a4-dflash`, `a4-mtp`, `mallard`, `vnext`, `oracle`, `nl4-precision`, `minimal`).

## Usage

```bash
# List presets
./presets/launch.sh --list

# Pure-CPU dry-run (checks headers, speculative compatibility, and 4-tier VRAM ledger)
./presets/launch.sh a4-dflash --dry-run

# Launch live server (set ROCR_VISIBLE_DEVICES=1 on multi-GPU systems where device 0 is display)
./presets/launch.sh a4-dflash
```

## Presets

| Preset | Trunk & Head | KV / Attention | Drafter(s) | Primary Role |
|---|---|---|---|---|
| `a4-dflash` | `W4` + `W4_H1024` + `W4A4 all` (`PV3`) | Paged `Q8/Q8` (`--pool auto`), `active=16K` | `DFlash2` + `SAM` (`adaptive`) | Primary daily / code throughput |
| `a4-mtp` | `W4` + `W4_H1024` + `W4A4 all` (`PV3`) | Paged `Q8/Q8` (`--pool auto`), `active=16K` | `Native MTP k=2` + `SAM` | Long-pool (`~90K`) prose & zero-miss |
| `mallard` | `Obit-Mallard` `W4` + `W4_H1024` + `W4A4 all` | `.g2ml` MLA (`active=4K`) + `W8 o` | `DFlash2` + `SAM` (`adaptive`) | Ultra-long `128K` in VRAM (`0` H2D) |
| `vnext` | `DaisyRose` `W4` + `W4_H1024` + `W4A4 all` | Distilled `.g2ml` (`idx_int8=1`, `blk=8`) + `W8 o` | `MTP k=2` + `MALL-DMTP` (`--max-draft 3`) + `SAM` | Flagship `128K` / `262K` MLA thesis |
| `oracle` | `W4` + `W8_ROW` + `W4A8` (`FP32 P@V`) | Paged `Q8/Q8` (`--pool auto`) + `W8 kvo` | None (`--no-sam`) | Non-speed parity & quality baseline |
| `nl4-precision` | `NL4-I8-G256 v2` (`W8_ROW`) + `FP32 P@V` | Paged `Q8/Q8` (`--pool auto`) + `W8 kvo` | `Native MTP k=2` + `SAM` | Quantization quality build |
| `minimal` | `W4` + `W4_H1024` + `W4A4 all` (`PV3`) | Paged `Q8/Q8` (`--pool auto`), `active=16K` | `SAM` only | Minimal standalone max-pool baseline |

## Common Overrides

```bash
# Q-5 benchmark reasoning/budget defaults (xhigh, 32K thinking budget, 32K max_tokens)
BENCH_Q5=1 ./presets/launch.sh a4-dflash

# Speed profile (active=8K for <=96K tranches)
SPEED_ACTIVE8K=1 ./presets/launch.sh a4-dflash

# Flagship vnext at 262K full-VRAM context
CTX=262144 POOL=16384 ./presets/launch.sh vnext --dry-run

# Raw <think>...</think> output in message.content instead of split reasoning_content
REASONING_FORMAT=raw ./presets/launch.sh a4-dflash
```

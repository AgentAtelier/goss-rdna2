# Hardware Tuning & GPU Hygiene — RX 6800 (`gfx1030`) power envelope, clocks and device isolation

Silicon profile, device-isolation rules, testbed power-cap / undervolt sweep (`197 W / -75 mV`), and telemetry hygiene for AMD Radeon RX 6800 (`gfx1030`). Note: `197 W / -75 mV` was our experimental testbed configuration for reproducible measurements, not a mandatory setting for outside users.

---

## 1. RX 6800 Physical Profile

| Parameter | Value |
|---|---|
| Architecture | RDNA2 (`gfx1030`, Wave32, `60` CUs / `30` WGPs, PCI ID `0x73bf`) |
| Usable VRAM | `16,185 MiB` (`hipMemGetInfo`; `384 MiB` default reserve, `256 MiB` hard floor) |
| Infinity Cache (MALL) | `128 MiB` (`<= 64 MiB/L` active KV cap; `<= 96 MiB` drafter burst cap) |
| GDDR6 Bandwidth | `~445 GB/s` empirical sustained decode ceiling |
| PCIe Gen4 H2D | `27.98 GB/s` wire ceiling (`19.11 GB/s` double-buffered cold KV scatter) |
| Reference Board Safety Cap | `<= 215 W` | Project safety ceiling on the reference card (not a universal RX 6800 limit; check your card's stock `power1_cap_max`) |
| Testbed Measurement Envelope | **`197 W` power cap + `OD_VDDGFX_OFFSET = -75 mV` (`0 BOOTUP_DEFAULT / auto`)** *(testbed only; see safety note below)* |

---

## 2. Multi-GPU Discovery, Isolation & Environment Variables

Do **not** assume device `1` is the RX 6800 on every multi-GPU host. Discover the device index first (`rocm-smi`, `rocminfo`, or `/sys/bus/pci/devices/*/device` == `0x73bf`), then export `ROCR_VISIBLE_DEVICES=<idx>` and explicitly unset `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and `HSA_OVERRIDE_GFX_VERSION`:

- **Multi-GPU hosts:** Set `ROCR_VISIBLE_DEVICES=<rx6800_idx>` (`1` on our reference host where device `0` was the display card) with the other three variables unset.
- **Single-GPU hosts:** Leave `ROCR_VISIBLE_DEVICES` unset or set `0` with the other three variables unset.
- **GPU-free dry-run / build / test:** Export all four empty (`ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=`). Both `Makefile` (`CPU_ENV`) and `presets/launch.sh --dry-run` enforce this automatically.

---

## 3. Power Cap & Undervolt (`PR3` Silicon Sweep)

Under the strict `<= 215 W` hardware safety ceiling, `PR3` evaluated conservative negative `OD_VDDGFX_OFFSET` steps (`0, -25, -50, -65, -75 mV`) and power caps (`215 W` vs `197 W`) on `a4-dflash` (`W4_H1024`, `--prefill-a4 all`, `pool=66560`, `19` legs, `9,441` `0.2 s` telemetry samples):

| Envelope | `4K` Prefill (`tok/s`) | `64K` Prefill (`tok/s`) | `N=8` Decode (`tok/s`) | `PR4 PV3` `64K` (`tok/s`) | Power / Efficiency Note |
|---|---:|---:|---:|---:|---|
| `215 W / 0 mV` *(warm stock)* | `1,089.0` | `661.25` | `134.38` | `822.68` | Baseline (`94.0 °C` junction @ `64K`) |
| `215 W / -50 mV` *(+25 mV margin)* | `1,117.6` (`+2.63%`) | `677.15` (`+2.41%`) | `136.70` (`+1.73%`) | — | Reaches `2,320 MHz` ceiling at `64K` |
| `215 W / -75 mV` | `1,131.3` (`+3.89%`) | `681.78` (`+3.11%`) | `137.15` (`+2.07%`) | `854.31` (`+3.85%`) | `208.0–209.5 W`, `+5.50%..+5.81% tok/W` |
| **`197 W / -75 mV`** *(standing)* | **`1,107.2`** (`+1.67%`) | **`672.14`** (`+1.65%`) | **`135.53`** (`+0.86%`) | **`853.32`** (`+3.72%`) | **`+11.50%..+13.2% tok/W`**, `-18..19 W`, `-3..4 °C` (`91 °C` max) |

At `0 mV`, `197 W` loses `-2.1%..-2.5%` vs `215 W`; paired with `-75 mV`, **`197 W / -75 mV` beats warm stock `215 W / 0 mV` on every workload** while reducing board power by `~18–19 W` and junction temperature by `3–4 °C`.

### Mandatory Silicon Stability & Silent-Flip Warning

> [!CAUTION]
> **Undervolt margins are card-specific and failures can be silent.**
> On the reference RX 6800 at `197 W`, `-85 mV` passed all parity checks (`PR3` + `PR4 PV3`), while **`-95 mV` produced a silent logit hash flip on `PR4 PV3` (`a7457b7d24f8fc53 != 3966154cc70cf51a`) with zero GPU crashes and zero `dmesg` errors**.
>
> Never apply `-75 mV` blindly to a different card. Step down gradually (`-25 -> -50 -> -65 -> -75 mV`) and verify bit-exact parity via `bin/goss-eval` (`--kld-2k` / `--longctx-kld`) at each step. Use `-50 mV` (`+35 mV` below the `-85 mV` pass / `-95 mV` flip boundary) or `-65 mV` for extra unattended margin.

---

## 4. Reference Systemd Unit (`rx6800-power.service`)

Adjust the PCI bus path (`0000:0a:00.0`) to match your system's RX 6800 (`device == 0x73bf`). Note that `ExecStop` restores `215 W` because that was the reference card's prior stock cap — substitute your own card's stock cap if adapting this unit:

```ini
[Unit]
Description=RX 6800 197W power cap and -75mV undervolt
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -ec 'pci=/sys/bus/pci/devices/0000:0a:00.0; [ "$(cat "$pci/device")" = "0x73bf" ]; for f in "$pci"/hwmon/hwmon*/power1_cap; do [ -w "$f" ] && printf "197000000\n" > "$f" && break; done; printf "vo -75\n" > "$pci/pp_od_clk_voltage"; printf "c\n" > "$pci/pp_od_clk_voltage"'
ExecStop=/bin/sh -ec 'pci=/sys/bus/pci/devices/0000:0a:00.0; [ "$(cat "$pci/device")" = "0x73bf" ]; printf "vo 0\n" > "$pci/pp_od_clk_voltage"; printf "c\n" > "$pci/pp_od_clk_voltage"; for f in "$pci"/hwmon/hwmon*/power1_cap; do [ -w "$f" ] && printf "215000000\n" > "$f" && break; done'

[Install]
WantedBy=multi-user.target
```

---

## 5. Closed Hardware Tweaks & Telemetry Discipline

- **Do not use `pp_power_profile_mode = 5 COMPUTE`:** Measured warm steady-state delta was `+0.02%..+0.06%` (`215 W`) and `-0.13%..+0.01%` (`197 W`) while forcing manual DPM lock. Keep `0 BOOTUP_DEFAULT` (`auto`).
- **`pp_dpm_mclk` is read-only / unobservable under load:** On `gfx1030` `auto` DPM, `pp_dpm_mclk` reads empty under load; rely on `eval/scripts/telemetry.py` (`sclk`, `power_w`, `power_cap_w`, `temp_edge_c`, `temp_junction_c`, `vram_used_bytes`, `gtt_used_bytes`) at `0.2 s` intervals instead.
- **Zero net GTT change (`gtt_delta = 0 B`):** Every preset reserves `>= 358 MiB` free VRAM (`vram_free_mib`), holding `mem_info_gtt_used` equal before and after every benchmark window (`0 B` net delta). Note: `gtt_delta = 0 B` establishes no measured net increase in GTT allocation across the run; it does not independently rule out transient internal allocations or explicitly managed host-memory traffic (such as host-resident FP16 embeddings or SDMA sidecar streaming).

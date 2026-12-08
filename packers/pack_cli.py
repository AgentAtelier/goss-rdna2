#!/usr/bin/env python3
"""pack_cli.py — Unified Goss packer CLI entry point.

Subcommands:
  trunk         Pack BF16 safetensors -> .goss v1/v2 (SymW4G256 RTN)
  mallard       Pack Mallard BF16 -> .goss + .g2ml + W8 o_proj sidecar
  dmtp          Pack DFlash2 / DMTP drafter -> .g2dm
  native-mtp    Pack DaisyRose native mtp.* -> .g2mt (NL4)
  w8-gqa-sidecar Pack W8_ROW GQA k/v/o sidecar -> .bin
  mall-drafter  Pack MALL-resident Nano-EAGLE3 -> .g2md
  nl4-calibrate Run 64L sequential NL4_I8_G256 GPTQ calibration & pack
  remap         Extract or verify standalone token_remap[V]
  splice-head   Splice trunk tensors from one .goss with output.weight from another (-> v2)
"""
from __future__ import annotations

import sys
from pathlib import Path

PACKERS_DIR = Path(__file__).resolve().parent
if str(PACKERS_DIR) not in sys.path:
    sys.path.insert(0, str(PACKERS_DIR))

SUBCOMMANDS = {
    "trunk": ("goss_pack", "main_rtn"),
    "mallard": ("pack_mallard", "main"),
    "dmtp": ("pack_dmtp", "main"),
    "native-mtp": ("pack_native_mtp", "main"),
    "w8-gqa-sidecar": ("pack_w8_gqa_sidecar", "main"),
    "mall-drafter": ("pack_mall_drafter", "main"),
    "nl4-calibrate": ("calibrate_pack_nl4", "main"),
    "remap": ("token_remap", "main"),
    "splice-head": ("splice_goss_head", "main"),
}


def _usage() -> str:
    cmds = ", ".join(sorted(SUBCOMMANDS))
    return f"Usage: pack_cli.py <subcommand> [args...]\nSubcommands: {cmds}"


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    sub = args[0]
    if sub not in SUBCOMMANDS:
        print(f"Unknown subcommand {sub!r}\n{_usage()}", file=sys.stderr)
        return 2
    mod_name, fn_name = SUBCOMMANDS[sub]
    mod = __import__(mod_name)
    fn = getattr(mod, fn_name)
    return int(fn(args[1:]))


if __name__ == "__main__":
    raise SystemExit(main())

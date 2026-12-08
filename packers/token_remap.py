#!/usr/bin/env python3
"""Standalone P1G-EU / pruned-vocab `token_remap[V]` utilities & CLI.

Decouples the 541,600-byte `uint32_t token_remap[135400]` table from the
14 GiB `.goss` trunk container so drafter/eval tools no longer require a full
`.goss` path just to read the vocabulary mapping.

Supports:
  - Loading & validating raw `<u4` remap binaries (strictly increasing, bounded).
  - Extracting `token_remap` from any `.goss` v1/v2 or `SF1\\0` container.
  - Extracting `token_remap` from a pruned GGUF + HF `tokenizer.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

P1G_EU_VOCAB_SIZE = 135400
P1G_EU_ORIG_VOCAB_SIZE = 248320
P1G_EU_REMAP_SHA256 = "61a9fb09d0b59375c007dbc5df0c2b2c5b94343e6c9c52b0428072d7e766dc9c"
P1G_EU_MASK_TOKEN_IDX = 135150
P1G_EU_MASK_ORIG_ID = 248070

DEFAULT_REMAP_REL_PATH = Path("models/tokenizers/p1g-eu-token-remap-135400.bin")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_remap_path() -> Path:
    return repo_root() / DEFAULT_REMAP_REL_PATH


def validate_token_remap(
    remap: np.ndarray,
    orig_vocab: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> str:
    """Validate strictly-increasing uint32 remap array and return its SHA-256 hex."""
    arr = np.ascontiguousarray(remap, dtype="<u4")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"token_remap must be a non-empty 1-D array, got shape={arr.shape}")
    if arr.size > 1 and not bool(np.all(np.diff(arr.astype(np.int64)) > 0)):
        raise ValueError("token_remap must be strictly increasing uint32")
    if orig_vocab is not None and int(arr.max()) >= orig_vocab:
        raise ValueError(f"token_remap max id {int(arr.max())} >= orig_vocab_size {orig_vocab}")
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"token_remap SHA-256 mismatch: got {digest}, expected {expected_sha256}")
    return digest


def load_token_remap(
    path: Path,
    orig_vocab: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> np.ndarray:
    """Load and validate a standalone raw `<u4` token_remap binary."""
    raw = Path(path).read_bytes()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise ValueError(f"Invalid token_remap file byte length {len(raw)}: {path}")
    arr = np.frombuffer(raw, dtype="<u4").copy()
    validate_token_remap(arr, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
    return arr


def extract_from_goss(
    goss_path: Path,
    expected_sha256: Optional[str] = None,
) -> np.ndarray:
    """Extract `uint32_t token_remap[vocab_size]` from a `.goss` v1/v2 or `SF1\\0` container."""
    with open(goss_path, "rb") as f:
        hdr = f.read(112)
        if len(hdr) < 72:
            raise ValueError(f"Short .goss header: {goss_path}")
        magic, version, _dm, _dff, _nl, vocab_size, *_rest, remap_offset, _po, _fb = struct.unpack(
            "<4s9I4Q", hdr[:72]
        )
        orig_vocab = struct.unpack("<I", hdr[72:76])[0]
        if magic not in (b"GOSS", b"SF1\x00"):
            raise ValueError(f"Invalid .goss magic {magic!r} in {goss_path}")
        if version not in (1, 2):
            raise ValueError(f"Unsupported .goss version {version} in {goss_path}")
        if vocab_size == 0 or remap_offset < 4096:
            raise ValueError(f"Invalid .goss vocab_size={vocab_size} remap_offset={remap_offset}")
        f.seek(remap_offset)
        raw = f.read(vocab_size * 4)
        if len(raw) != vocab_size * 4:
            raise ValueError(f"Truncated token_remap in {goss_path}")
    arr = np.frombuffer(raw, dtype="<u4").copy()
    validate_token_remap(arr, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
    return arr


def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f, vtype: int, keep_str_array: bool = False):
    if vtype in (0, 1, 7):
        return struct.unpack("<B" if vtype != 1 else "<b", f.read(1))[0]
    if vtype in (2, 3):
        return struct.unpack("<H" if vtype == 2 else "<h", f.read(2))[0]
    if vtype in (4, 5, 6):
        fmt = {4: "<I", 5: "<i", 6: "<f"}[vtype]
        return struct.unpack(fmt, f.read(4))[0]
    if vtype == 8:
        return _gguf_read_str(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type == 8:
            if keep_str_array:
                return [_gguf_read_str(f) for _ in range(count)]
            for _ in range(count):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, os.SEEK_CUR)
            return None
        elem_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        f.seek(count * elem_sizes[elem_type], os.SEEK_CUR)
        return None
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def extract_from_gguf(gguf_path: Path, tokenizer_json: Path, orig_vocab_size: int) -> np.ndarray:
    """Extract exact uint32 token_remap[V] mapping pruned GGUF vocab IDs -> BF16 IDs."""
    gguf_tokens: Optional[List[str]] = None
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path} is not a valid GGUF file (magic={magic!r})")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            key = _gguf_read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.tokens":
                gguf_tokens = _gguf_read_val(f, vtype, keep_str_array=True)
                break
            _gguf_read_val(f, vtype, keep_str_array=False)

    if gguf_tokens is None:
        raise RuntimeError(f"tokenizer.ggml.tokens not found in {gguf_path}")

    with open(tokenizer_json, "r", encoding="utf-8") as f:
        tok = json.load(f)

    vocab: Dict[str, int] = dict(tok["model"]["vocab"])
    for at in tok.get("added_tokens", []):
        vocab[at["content"]] = int(at["id"])

    pad_re = re.compile(r"^\[PAD(\d+)\]$")
    remap = np.empty(len(gguf_tokens), dtype="<u4")
    for i, token_str in enumerate(gguf_tokens):
        orig_id = vocab.get(token_str)
        if orig_id is None:
            m = pad_re.match(token_str)
            if m is not None:
                orig_id = int(m.group(1))
            else:
                raise KeyError(f"GGUF token #{i} ({token_str!r}) not found in {tokenizer_json}")
        if not (0 <= orig_id < orig_vocab_size):
            raise ValueError(f"Remapped token ID {orig_id} out of range [0, {orig_vocab_size})")
        remap[i] = orig_id

    validate_token_remap(remap, orig_vocab=orig_vocab_size)
    return remap


def write_token_remap(
    remap: np.ndarray,
    out_path: Path,
    orig_vocab: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> str:
    """Validate and atomically write raw `<u4` token_remap binary; return SHA-256."""
    arr = np.ascontiguousarray(remap, dtype="<u4")
    digest = validate_token_remap(arr, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        tmp.write_bytes(arr.tobytes())
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return digest


def resolve_remap(
    remap_file: Optional[Path] = None,
    remap_goss: Optional[Path] = None,
    gguf_vocab: Optional[Path] = None,
    tokenizer_json: Optional[Path] = None,
    orig_vocab: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> np.ndarray:
    """Load remap from explicit --remap-file, default staged remap, --remap-goss, or --gguf-vocab."""
    if remap_file is not None:
        return load_token_remap(remap_file, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
    if remap_goss is not None:
        return extract_from_goss(remap_goss, expected_sha256=expected_sha256)
    if gguf_vocab is not None:
        if tokenizer_json is None or orig_vocab is None:
            raise ValueError("tokenizer_json and orig_vocab are required with --gguf-vocab")
        arr = extract_from_gguf(gguf_vocab, tokenizer_json, orig_vocab)
        validate_token_remap(arr, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
        return arr
    cand = default_remap_path()
    if cand.is_file():
        return load_token_remap(cand, orig_vocab=orig_vocab, expected_sha256=expected_sha256)
    raise ValueError("One of --remap-file, --remap-goss, or --gguf-vocab is required")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Standalone token_remap tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_goss = sub.add_parser("extract-goss", help="Extract token_remap from a .goss file")
    p_goss.add_argument("--goss", type=Path, required=True)
    p_goss.add_argument("--out", type=Path, required=True)
    p_goss.add_argument("--expected-sha256", type=str, default=None)

    p_gguf = sub.add_parser("extract-gguf", help="Extract token_remap from GGUF + tokenizer.json")
    p_gguf.add_argument("--gguf", type=Path, required=True)
    p_gguf.add_argument("--tokenizer", type=Path, required=True)
    p_gguf.add_argument("--orig-vocab", type=int, default=P1G_EU_ORIG_VOCAB_SIZE)
    p_gguf.add_argument("--out", type=Path, required=True)
    p_gguf.add_argument("--expected-sha256", type=str, default=None)

    p_ver = sub.add_parser("verify", help="Verify a standalone token_remap binary")
    p_ver.add_argument("path", type=Path)
    p_ver.add_argument("--orig-vocab", type=int, default=None)
    p_ver.add_argument("--expected-sha256", type=str, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "extract-goss":
        arr = extract_from_goss(args.goss, expected_sha256=args.expected_sha256)
        digest = write_token_remap(arr, args.out, expected_sha256=args.expected_sha256)
        print(f"Wrote {args.out} (V={arr.size:,}, sha256={digest})")
        return 0
    if args.cmd == "extract-gguf":
        arr = extract_from_gguf(args.gguf, args.tokenizer, args.orig_vocab)
        digest = write_token_remap(arr, args.out, orig_vocab=args.orig_vocab, expected_sha256=args.expected_sha256)
        print(f"Wrote {args.out} (V={arr.size:,}, sha256={digest})")
        return 0
    arr = load_token_remap(args.path, orig_vocab=args.orig_vocab, expected_sha256=args.expected_sha256)
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    print(f"OK {args.path}: V={arr.size:,} range=[{int(arr.min())}, {int(arr.max())}] sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

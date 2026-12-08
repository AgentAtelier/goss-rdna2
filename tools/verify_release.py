#!/usr/bin/env python3
"""Release hygiene, link integrity, HSACO, and packer smoke gate (CPU-only)."""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATH_SNIPPETS = (
    "/" + "home/mrg",
    "/" + "mnt/backup",
    "/" + "Users/",
    "../experiments",
    "../goss2",
)
FORBIDDEN_PRIVATE_IDENTIFIERS = (
    "schmelz",
    "yolanda",
    "grengewald",
    "eislek",
    "larochette",
    "remich",
    "godot",
    "gpu-handoff",
    "stage4_medium",
    "mango",
    "proton.com",
)
# Files that define the forbidden-pattern lists themselves.
PATH_SCAN_ALLOWLIST = {
    "tests/cpu/test_eval_suite.py",
    "tools/verify_release.py",
}

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
)

FORBIDDEN_TRACKED_SUFFIXES = (
    ".goss",
    ".g2ml",
    ".g2mt",
    ".g2dm",
    ".g2md",
    ".gguf",
    ".safetensors",
    ".pt",
    ".bin",
)

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "NOTICE",
    "Makefile",
    "models/ARTIFACTS.json",
    "models/README.md",
    "docs/ROADMAP.md",
    "docs/DATA_AND_PROVENANCE.md",
    "docs/DATASET_MANIFEST.json",
    "docs/BUILD_OPTIONS.md",
    "docs/BENCHMARKS.md",
    "docs/QUICKSTART.md",
    "docs/HARDWARE_TUNING.md",
    "docs/NEGATIVE_RESULTS.md",
    "presets/README.md",
    "presets/launch.sh",
    "presets/a4-dflash.env",
    "presets/a4-mtp.env",
    "presets/mallard.env",
    "presets/vnext.env",
    "presets/oracle.env",
    "presets/nl4-precision.env",
    "presets/minimal.env",
    "packers/README.md",
    "eval/README.md",
)

DOC_FILES_FOR_LINK_CHECK = (
    "README.md",
    "NOTICE",
    "presets/README.md",
    "packers/README.md",
    "eval/README.md",
    "models/README.md",
)

EXPECTED_PACKER_SUBCOMMANDS = (
    "trunk",
    "mallard",
    "dmtp",
    "native-mtp",
    "w8-gqa-sidecar",
    "mall-drafter",
    "nl4-calibrate",
    "remap",
    "splice-head",
)

SKIP_WALK_DIRS = {
    ".git",
    ".venv-rocm",
    ".rocprofv3",
    "build",
    "bin",
    "models",
    "results",
    "data",
    "__pycache__",
}

LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def list_repo_files(root: Path) -> List[Path]:
    git_dir = root / ".git"
    if git_dir.exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=True,
            capture_output=True,
        )
        out: List[Path] = []
        for raw in res.stdout.split(b"\x00"):
            if not raw:
                continue
            p = root / raw.decode("utf-8")
            if p.is_file():
                out.append(p)
        return sorted(out)

    # Clean-archive checkout without .git
    out = []
    for cur, dirs, files in os.walk(root):
        cur_p = Path(cur)
        rel_dir = cur_p.relative_to(root)
        if rel_dir == Path("."):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_WALK_DIRS)
        else:
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if fn.endswith(".pyc") or fn == "config.local.mk":
                continue
            out.append(cur_p / fn)
    return out


def check_hygiene(root: Path, files: Iterable[Path]) -> List[str]:
    errors: List[str] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        if p.suffix.lower() in FORBIDDEN_TRACKED_SUFFIXES:
            errors.append(f"Forbidden tracked binary/weight file: {rel}")
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        if rel not in PATH_SCAN_ALLOWLIST:
            for pat in FORBIDDEN_PATH_SNIPPETS:
                if pat in txt:
                    errors.append(f"Forbidden local/private path {pat!r} in {rel}")
            lower_txt = txt.lower()
            for ident in FORBIDDEN_PRIVATE_IDENTIFIERS:
                if ident in lower_txt:
                    errors.append(f"Forbidden private/identifying string {ident!r} in {rel}")

        for sec_re in SECRET_PATTERNS:
            if sec_re.search(txt):
                errors.append(f"Potential secret/token matching {sec_re.pattern!r} in {rel}")
    return errors


def check_required_files(root: Path) -> List[str]:
    errors: List[str] = []
    for rel in REQUIRED_FILES:
        p = root / rel
        if not p.is_file():
            errors.append(f"Missing required release file: {rel}")
        elif p.stat().st_size == 0:
            errors.append(f"Empty required release file: {rel}")
    return errors


def _strip_code(md_text: str) -> str:
    md_text = FENCE_RE.sub("", md_text)
    return INLINE_CODE_RE.sub("", md_text)


def check_markdown_links(root: Path) -> List[str]:
    errors: List[str] = []
    md_paths: Set[Path] = {root / rel for rel in DOC_FILES_FOR_LINK_CHECK}
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_paths.update(sorted(docs_dir.glob("*.md")))

    for md in sorted(md_paths):
        if not md.is_file():
            continue
        rel_md = md.relative_to(root).as_posix()
        is_branch_report = md.parent == docs_dir and md.name.startswith("BRANCH")
        cleaned = _strip_code(md.read_text(encoding="utf-8"))
        for m in LINK_RE.finditer(cleaned):
            raw_target = (m.group(1) or m.group(2) or "").strip()
            if not raw_target:
                continue
            target = raw_target.split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md.parent / target_path).resolve()
            try:
                rel_resolved = resolved.relative_to(root.resolve()).as_posix()
            except ValueError:
                errors.append(f"Markdown link escapes repository root in {rel_md}: {raw_target}")
                continue
            if not resolved.exists():
                # Historical Branch 3-6 reports cite untracked results/ run logs.
                if is_branch_report and (rel_resolved.startswith("results/") or rel_resolved == "results"):
                    continue
                errors.append(f"Broken markdown link in {rel_md}: {raw_target} -> {rel_resolved}")
    return errors


def check_linked_hsaco(root: Path, rocm: Path) -> List[str]:
    audit_script = root / "tools/audit_hsaco.py"
    bins = [
        root / "bin/goss-server",
        root / "bin/goss-eval",
        root / "bin/goss-bench-eval",
    ]
    specs = [f"{b}:185" for b in bins if b.is_file()]
    if not specs:
        return []
    cmd = [sys.executable, str(audit_script), "--rocm", str(rocm), "-q", *specs]
    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if res.returncode != 0:
        return [f"Linked HSACO audit failed:\n{res.stdout}\n{res.stderr}".strip()]
    return []


def check_python_and_packers(root: Path) -> List[str]:
    errors: List[str] = []
    for folder in ("packers", "eval/scripts", "tools"):
        base = root / folder
        if not base.is_dir():
            continue
        for py in sorted(base.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            try:
                py_compile.compile(str(py), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"Python syntax error in {py.relative_to(root)}: {exc}")

    res = subprocess.run(
        [sys.executable, str(root / "packers/pack_cli.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        errors.append(f"pack_cli.py --help failed (rc={res.returncode}): {res.stderr.strip()}")
        return errors

    for sub in EXPECTED_PACKER_SUBCOMMANDS:
        if sub not in res.stdout:
            errors.append(f"pack_cli.py --help missing subcommand {sub!r}")
    return errors


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify public release readiness (CPU-only)")
    ap.add_argument(
        "--rocm",
        default=os.environ.get("ROCM_PATH", "/opt/rocm"),
        help="Path to ROCm toolchain for linked binary HSACO audit",
    )
    ap.add_argument(
        "--skip-hsaco",
        action="store_true",
        help="Skip multi-bundle HSACO audit on bin/goss-* binaries",
    )
    args = ap.parse_args(argv)

    files = list_repo_files(REPO_ROOT)
    errors: List[str] = []
    errors.extend(check_required_files(REPO_ROOT))
    errors.extend(check_hygiene(REPO_ROOT, files))
    errors.extend(check_markdown_links(REPO_ROOT))
    errors.extend(check_python_and_packers(REPO_ROOT))
    if not args.skip_hsaco:
        errors.extend(check_linked_hsaco(REPO_ROOT, Path(args.rocm)))

    if errors:
        for e in errors:
            print(f"[RELEASE CHECK FAIL] {e}", file=sys.stderr)
        return 1

    print(
        f"[RELEASE CHECK PASS] scanned={len(files)} files, "
        f"required_docs={len(REQUIRED_FILES)}, "
        f"packer_subcommands={len(EXPECTED_PACKER_SUBCOMMANDS)}, "
        f"hsaco_linked={'skipped' if args.skip_hsaco else 'verified'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

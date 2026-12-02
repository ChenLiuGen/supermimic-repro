#!/usr/bin/env python3
"""Fail if a repository file contains obvious secrets or machine-specific data.

This is a *defence in depth* check, not a replacement for reading the diff.  It
is intentionally conservative: the patterns below cover home directories,
common API-key prefixes, private keys, internal IP ranges, personal e-mail
addresses and a few project-specific leaks (HF token names, W&B keys).

Usage:
    python scripts/check_sensitive.py                 # scan the current tree
    python scripts/check_sensitive.py --root . --verbose

Exit code 1 on findings; 0 when clean.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git",
    "data",
    "logs",
    "results",
    "checkpoints",
    "wandb",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".uv-cache",
    ".uv-python",
    ".torch_cache",
    ".warp_cache",
    "scratch",
    # local reference clones / preview copies, not part of the release tree
    "mjlab_research",
    "supermimic",
    "repro",
    "release_preview",
}
SKIP_FILES = {"uv.lock", "package-lock.json", "pnpm-lock.yaml", "check_sensitive.py"}
TEXT_SUFFIXES = {
    ".md",
    ".py",
    ".sh",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".txt",
    ".cff",
    ".cfg",
    ".ini",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".xml",
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
}

ALLOW_SUBSTRINGS = (
    "/home/[^/ ]+",  # regex examples in the playbook / scanner
    "/Users/[^/ ]+",
    "you@example.com",
    "noreply@",
    "git@github.com",
    "user@host",
    "you@",
    "YOUR_",
)

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("home-directory", re.compile(r"(?<![\w.])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("windows-home", re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9._-]+")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github-token", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private-key", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
    ("wandb-key", re.compile(r"WANDB_API_KEY\s*=\s*(?!<|your-|YOUR_)[^\s#]+")),
    ("password", re.compile(r"(?i)\bpassword\s*=\s*(?!<|your-|YOUR_)[^\s#]+")),
    (
        "internal-ip",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("personal-email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("project-token-name", re.compile(r"\bgenhf\b")),
]


def is_text(path: Path) -> bool:
    if path.name in SKIP_FILES:
        return False
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    if path.name in {".gitignore", ".gitattributes", ".editorconfig"}:
        return True
    return False


def iter_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name in SKIP_FILES:
            continue
        if not is_text(p):
            continue
        try:
            if p.stat().st_size > 2_000_000:
                continue
        except OSError:
            continue
        yield p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    findings: list[tuple[Path, int, str, str]] = []

    for path in iter_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(s in line for s in ALLOW_SUBSTRINGS):
                continue
            for name, pat in PATTERNS:
                if pat.search(line):
                    findings.append((path, lineno, name, line.strip()[:160]))
                    break

    if findings:
        print(f"found {len(findings)} potential sensitive line(s):", file=sys.stderr)
        for path, lineno, name, line in findings:
            rel = path.relative_to(root)
            print(f"  {rel}:{lineno}: [{name}] {line}", file=sys.stderr)
        sys.exit(1)
    print(f"clean: scanned {sum(1 for _ in iter_files(root))} text files under {root}")


if __name__ == "__main__":
    main()

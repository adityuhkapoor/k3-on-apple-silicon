#!/usr/bin/env python3
"""Fail closed when personal identifiers enter a commit or push."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def _patterns() -> tuple[re.Pattern[str], ...]:
    # Keep identifiers split so this guard cannot match its own source file.
    user = "aditya" + "kapoor"
    host = "Adityas" + "-MacBook-Pro.local"
    project = "ps5" + "-for-compute"
    return tuple(
        re.compile(value, re.IGNORECASE)
        for value in (
            user,
            user + "@",
            host,
            "/Users/" + user + "/",
            project,
        )
    )


def _git(*args: str) -> bytes:
    return subprocess.check_output(("git", *args), stderr=subprocess.DEVNULL)


def _scan_blob(label: str, payload: bytes, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    text = payload.decode("utf-8", errors="replace")
    findings: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        if any(pattern.search(line) for pattern in patterns):
            findings.append(f"  {label}:{number}: {line[:240]}")
    return findings


def _staged_files() -> list[str]:
    raw = _git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    return [item.decode("utf-8", errors="surrogateescape") for item in raw.split(b"\0") if item]


def _tree_files(tree: str) -> list[str]:
    raw = _git("ls-tree", "-r", "-z", "--name-only", tree)
    return [item.decode("utf-8", errors="surrogateescape") for item in raw.split(b"\0") if item]


def scan_staged() -> list[str]:
    patterns = _patterns()
    findings: list[str] = []
    for path in _staged_files():
        try:
            payload = _git("show", f":{path}")
        except subprocess.CalledProcessError:
            continue
        findings.extend(_scan_blob(path, payload, patterns))
    return findings


def scan_tree(tree: str) -> list[str]:
    patterns = _patterns()
    findings: list[str] = []
    for path in _tree_files(tree):
        try:
            payload = _git("cat-file", "blob", f"{tree}:{path}")
        except subprocess.CalledProcessError:
            continue
        findings.extend(_scan_blob(path, payload, patterns))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true")
    group.add_argument("--tree")
    args = parser.parse_args()
    findings = scan_staged() if args.staged else scan_tree(args.tree)
    if findings:
        print("Privacy guard blocked the operation; personal identifiers were found:")
        print("\n".join(findings))
        print("Remove the identifier or use an explicitly reviewed sanitized export.")
        return 1
    print("Privacy guard passed: no personal identifiers found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

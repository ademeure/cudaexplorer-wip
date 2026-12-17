"""make quick's file sample: which of the reached test files a quick runs when SAMPLE=PCT asks for fewer.

    make quick SAMPLE=PCT SAMPLE_SEED=SEED        # testing/affected.py --sample PCT --sample-seed SEED

A quick always runs the test files the change adds or changes, whole. Of the other files it reaches it runs
PCT %: a file is in the sample when the first 8 hex digits of sha256("<seed>:<file>"), as a number, leave a
remainder under PCT when divided by 100, <file> being its path from the repo root. The seed is HEAD's commit
unless SAMPLE_SEED names one, so the same commit picks the same files and SAMPLE_SEED=<the printed seed> picks
them again elsewhere. Nothing is lost: make check-regular and make check-extreme run every test."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def default_seed(repo: Path) -> str:
    """HEAD's full commit id in ``repo``, or "no-head" when git cannot name one."""
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "no-head"


def chosen(path: str, seed: str, pct: float) -> bool:
    """Whether test file ``path`` (from the repo root) is in the ``pct`` % sample that ``seed`` picks."""
    if pct >= 100:
        return True
    return int(hashlib.sha256(f"{seed}:{path}".encode()).hexdigest()[:8], 16) % 100 < pct


def pick(paths, pct: float, seed: str) -> set:
    return {p for p in paths if chosen(p, seed, pct)}

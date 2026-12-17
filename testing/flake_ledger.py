#!/usr/bin/env python3
"""The flake ledger: one row per test that failed in a tier run and then passed when rerun alone.

testing/tier.py reruns a red leg's failures alone and records here the ones that pass. Such a test is still
red in its run, because a failure under load is a bug in the test or the code, but the ledger shows which tests
keep doing it, so they can be fixed first:

    python3 testing/flake_ledger.py report [--days 30] [--top 25]

The ledger is RSI_FLAKE_LEDGER, default <XDG_CACHE_HOME or ~/.cache>/rsi-tier/flake-ledger.jsonl, one JSON row a
line: {"time", "head", "unit", "tier", "test"}. A row names the test only, never its output, so a test that prints
a person's kernel text does not copy it into the ledger."""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "flake-ledger@2"


def ledger_path() -> Path:
    if os.environ.get("RSI_FLAKE_LEDGER"):
        return Path(os.environ["RSI_FLAKE_LEDGER"])
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "rsi-tier" / "flake-ledger.jsonl"


def _head() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def record(unit: str, tier: str, tests, path: Path | None = None) -> None:
    """Append a row for each test in ``tests`` that failed in ``unit``'s ``tier`` leg and passed alone."""
    path = path or ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    now, head = round(time.time()), _head()
    with open(path, "a") as f:
        for test in tests:
            f.write(json.dumps({"format": FORMAT, "time": now, "head": head, "unit": unit, "tier": tier,
                                "test": test}) + "\n")


def read_rows(path: Path | None = None) -> list[dict]:
    rows = []
    try:
        lines = (path or ledger_path()).read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("test"), str) and isinstance(row.get("time"), (int, float)):
            rows.append(row)
    return rows


def report(days: float, top: int, path: Path | None = None, now: float | None = None) -> list[tuple]:
    """The tests that passed alone most often in the last ``days``: [(count, test, unit), ...]."""
    since = (now or time.time()) - days * 86400
    counts = collections.Counter((r["test"], r.get("unit", "")) for r in read_rows(path) if r["time"] >= since)
    return [(n, test, unit) for (test, unit), n in counts.most_common(top)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="the tests that fail under load and pass alone")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--days", type=float, default=30)
    r.add_argument("--top", type=int, default=25)
    args = p.parse_args(argv)
    rows = report(args.days, args.top)
    if not rows:
        print(f"no test passed alone after failing in a run in the last {args.days:g} days ({ledger_path()})")
    for n, test, unit in rows:
        print(f"{n:4}  {unit:12}  {test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

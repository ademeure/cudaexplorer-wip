#!/usr/bin/env python3
"""Require /api/witness to route every schema variant to itself.

For each arch, every variant key of its schema is sent to a running viewer's /api/witness, and the
reply must say the witness it found decodes back to that same variant. Misroutes and failures go to
<output-dir>/witness_endpoint_unmatched_<arch>.json, and the exit status is 1 when any arch has one.

    python3 sass-isa/tools/audit_witness_endpoint.py --base-url http://127.0.0.1:8765 \
        --arches sm_103a,sm_100a --output-dir /tmp/witness-audit

A full arch sends one request per variant, a few thousand, so it takes minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable

ARCHES = ("sm_103a", "sm_90a", "sm_100a", "sm_120a")


def _request(base_url: str, body: dict[str, str]) -> dict:
    request = urllib.request.Request(
        f"{base_url}/api/witness",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def audit_arch(
    root: Path,
    output_dir: Path,
    base_url: str,
    arch: str,
    request: Callable[[str, dict[str, str]], dict] = _request,
) -> dict[str, int]:
    schema_path = root / ("schema.json" if arch == "sm_103a" else f"schemas/{arch}/schema.json")
    variants = sorted(json.loads(schema_path.read_text())["variants"])
    started = time.monotonic()
    unmatched: list[list[object]] = []
    for index, variant in enumerate(variants):
        body = {"vk": variant}
        if arch != "sm_103a":
            body["arch"] = arch
        try:
            response = request(base_url, body)
            if not response.get("matched"):
                unmatched.append([variant, response.get("landed_vk")])
        except Exception as exc:  # keep auditing after one endpoint failure
            unmatched.append([variant, f"ERR {type(exc).__name__}: {exc}"])
        if index % 500 == 0:
            print(f"{arch} {index}/{len(variants)} ({time.monotonic() - started:.0f}s)", flush=True)

    report = output_dir / f"witness_endpoint_unmatched_{arch}.json"
    report.write_text(json.dumps(unmatched, indent=2) + "\n")
    roots = Counter(variant.partition(".")[2].partition("_")[0] for variant, _ in unmatched)
    print(
        f"{arch}: {len(variants) - len(unmatched)}/{len(variants)} matched, "
        f"{len(unmatched)} unmatched ({time.monotonic() - started:.0f}s); "
        f"top unmatched: {roots.most_common(6)}",
        flush=True,
    )
    return {"total": len(variants), "matched": len(variants) - len(unmatched), "unmatched": len(unmatched)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="the sass-isa folder whose schemas the viewer serves (default: this one)")
    parser.add_argument("--arches", default=",".join(ARCHES),
                        help=f"comma-separated (default {','.join(ARCHES)})")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("VIEWER_AUDIT_OUTPUT_DIR", ".")),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VIEWER_BASE", "http://127.0.0.1:8765"),
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        arch: audit_arch(args.root.resolve(), args.output_dir.resolve(), args.base_url, arch)
        for arch in (a.strip() for a in args.arches.split(",")) if arch
    }
    print("SUMMARY:", json.dumps(summary, sort_keys=True), flush=True)
    return int(any(result["unmatched"] for result in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())

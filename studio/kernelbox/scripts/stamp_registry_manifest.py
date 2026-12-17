#!/usr/bin/env python3
"""Finalize a registry-gate manifest that lacks local provenance.

`kbox batch` can stamp provenance directly with `--git-sha` and
`--run-timestamp`; use this wrapper for a manifest copied from a remote runner
that had no reliable clock/git context. It stamps git_sha + a UTC timestamp
into meta without hand-pasted run IDs.

Usage: stamp_registry_manifest.py <manifest.json>
"""
from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path


def main(path: str, force: bool = False) -> int:
    p = Path(path)
    if not p.exists():
        print(f"stamp_registry_manifest: {p} not found (did the Modal run write it?)")
        return 1
    data = json.loads(p.read_text())
    meta = data.setdefault("meta", {})
    # Freshness gate: kbox_batch never writes stamped_at — only this script
    # does. A manifest that already carries one is a STALE pull from an
    # earlier run (the new run died before writing a manifest, and the Modal
    # volume kept the old file). Re-stamping it would forge provenance:
    # old-commit gate results re-labeled with the current HEAD + a fresh
    # timestamp. Refuse unless --force.
    if meta.get("stamped_at") and not force:
        print(
            f"stamp_registry_manifest: {p} was already stamped at "
            f"{meta['stamped_at']} (git {meta.get('git_sha', '?')[:12]}) — "
            "stale manifest from a previous run; the current run wrote no "
            "fresh manifest. Refusing to re-stamp (use --force to override)."
        )
        return 1
    try:
        meta["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        meta.setdefault("git_sha", "")
    meta["stamped_at"] = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"stamped {p}: {meta.get('passed', '?')}/{meta.get('ops', '?')} ops pass, "
          f"precision={meta.get('precision', '?')}, git={meta.get('git_sha', '')[:12] or '?'}")
    return 0


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--force"]
    raise SystemExit(main(argv[0] if argv
                          else ".modal_registry/registry/manifest_fp32.json",
                          force="--force" in sys.argv[1:]))

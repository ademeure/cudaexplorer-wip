"""The release's pins agree with each other.

DISTRIBUTION.json repeats the assembler's SHA-256, which scripts/build_runtime.py, sass-isa/tools/ruler.py
and kernelbox.modal_bins check, and records the Git ids of the source it was built from. rsi_core.distribution
pins each table's attestation. A merge that keeps one side of a pin would stop every source install, so it
fails here.
"""
from __future__ import annotations

import json
from pathlib import Path

from kernelbox import modal_bins
from rsi_core import distribution
import ruler

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "DISTRIBUTION.json").read_bytes())


def test_the_assembler_pins_agree():
    pinned = RELEASE["assembler_sha256"]
    assert ruler.GENERATIONS["source"]["sass"] == pinned
    assert modal_bins.PIN["sass"]["sha256"] == pinned


def test_the_attestation_digests_match_the_shipped_tables():
    assert sorted(distribution.ATTEST_VARIANTS_SHA256) == RELEASE["architectures"]
    for arch, digest in distribution.ATTEST_VARIANTS_SHA256.items():
        table = json.loads((ROOT / "sass-isa/schemas" / arch / "MANIFEST.json").read_bytes())
        assert table["files"]["corpus_attest.json"]["sha256"] == digest, arch

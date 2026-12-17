"""core/rsi_core/env.tsv names environment variables this checkout reads, by the folders that read them."""
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "core/rsi_core/env.tsv"


def rows():
    for line in REGISTRY.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split("\t")


def test_every_unit_is_a_folder_of_this_checkout():
    missing = {unit for name, units, *_ in rows() for unit in units.split(",") if not (ROOT / unit).is_dir()}
    assert not missing, f"env.tsv names units this checkout does not have: {sorted(missing)}"


@pytest.mark.tree_scan
def test_every_name_is_used_outside_the_registry():
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    words = set()
    for rel in tracked.decode().split("\0"):
        path = ROOT / rel
        if not rel or path == REGISTRY or path.is_symlink() or not path.is_file() or path.suffix in {
                ".gz", ".zst", ".pkl", ".png", ".woff2", ".cubin"}:
            continue
        words.update(re.findall(r"\b[A-Z_][A-Z0-9_]{1,}\b", path.read_text(encoding="utf-8", errors="ignore")))
    unused = [name for name, *_ in rows() if name not in words]
    assert not unused, f"env.tsv registers names nothing here mentions: {unused}"

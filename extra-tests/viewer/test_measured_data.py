"""measured/data/isa/<arch>/, the census /api/measured and /api/measured_matrix serve: each arch's records
bind to the shipped schema by the hash the loader checks, and no value points at records that do not ship
(experiment codes, commits, private paths) or at an architecture that does not ship."""
import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "measured" / "data" / "isa"
SCHEMAS = ROOT / "sass-isa" / "schemas"
ARCHS = sorted(p.name for p in DATA.iterdir() if p.is_dir())
UNSHIPPED = re.compile(r"\bE0\d{3}|\b[0-9a-f]{40}\b|/Users/|/mnt/|/home/|sm_107|isacensus|wiki/tools")


def _text(path):
    return gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()


@pytest.mark.parametrize("arch", ARCHS)
def test_the_census_binds_to_the_shipped_schema(arch):
    summary = json.loads((DATA / arch / "manifest.summary.json").read_text())
    schema = hashlib.sha256((SCHEMAS / arch / "schema.json").read_bytes()).hexdigest()
    assert schema.startswith(summary["schema_sha"])


@pytest.mark.parametrize("arch", ARCHS)
def test_no_value_names_an_unshipped_record(arch):
    for path in (DATA / arch).iterdir():
        found = UNSHIPPED.findall(_text(path))
        assert not found, (path.name, found[:5])


@pytest.mark.parametrize("arch", ARCHS)
def test_the_provenance_is_there(arch):
    runs = json.loads((DATA / arch / "runs.json").read_text())
    assert runs and all(r.get("gpu") and r.get("date") for r in runs)
    thr = json.loads((DATA / arch / "throughput.json").read_text())
    assert all("block" in r and "quality" in r for r in thr), "measurement conditions"

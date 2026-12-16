"""The instruction and scheduler tables match their recorded digests and the release's architecture list."""
import hashlib
import json
from pathlib import Path

import bundle_pins
from rsi_core import distribution

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "DISTRIBUTION.json").read_bytes())
SCHEMAS = ROOT / "sass-isa/schemas"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def test_every_instruction_table_matches_its_manifest():
    index = json.loads((SCHEMAS / "MANIFEST.json").read_bytes())["arches"]
    assert sorted(index) == sorted(RELEASE["architectures"])
    for arch, expected in index.items():
        manifest = SCHEMAS / arch / "MANIFEST.json"
        assert sha256(manifest) == expected, arch
        for name, entry in json.loads(manifest.read_bytes())["files"].items():
            assert sha256(manifest.with_name(name)) == entry["sha256"], f"{arch}/{name}"


def test_cuda_only_targets_ship_no_tables():
    assert RELEASE["cuda_only"] and all(distribution.cuda_only(arch) for arch in RELEASE["cuda_only"])
    assert not any(distribution.cuda_only(arch) for arch in RELEASE["architectures"])
    assert not [path for path in SCHEMAS.iterdir() if distribution.cuda_only(path.name)]


def test_scheduler_tables_match_their_pins():
    lines = []
    ok = bundle_pins.check(bundle_pins.load(), str(ROOT / "scheduler"), emit=lines.append)
    assert ok, "\n".join(map(str, lines))
    slim = json.loads((ROOT / "scheduler/SLIM.json").read_bytes())
    assert sorted(slim["arches"]) == sorted(RELEASE["architectures"])

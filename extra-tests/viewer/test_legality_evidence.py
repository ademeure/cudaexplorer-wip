"""Legality replies say when and how silicon was run (date, method, driver) from
viewer/server/legality_evidence.json, while that sidecar binds the shipped silicon_legality.json."""
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ISA = Path(__file__).resolve().parents[2] / "sass-isa"
SCHEMAS = ISA / "schemas"
SHIPPED = ("sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")


@pytest.fixture
def EV(monkeypatch):
    for p in (ISA, ISA / "tools"):
        monkeypatch.syspath_prepend(str(p))
    from viewer.server import evidence
    return evidence


@pytest.mark.parametrize("arch", SHIPPED)
def test_the_sidecar_binds_each_shipped_legality_file(EV, arch):
    got = EV._legality_evidence(str(SCHEMAS / arch / "silicon_legality.json"), arch)
    assert set(got) == {"date", "method", "driver"}, "rerun the sidecar's cut if the shipped file changed"


def test_a_changed_legality_file_loses_its_evidence(EV, tmp_path):
    other = tmp_path / "silicon_legality.json"
    other.write_bytes((SCHEMAS / "sm_100a" / "silicon_legality.json").read_bytes() + b"\n")
    assert EV._legality_evidence(str(other), "sm_100a") == {}
    assert EV._legality_evidence(str(SCHEMAS / "sm_100a" / "silicon_legality.json"), "sm_120a") == {}


def test_the_reply_meta_keeps_the_measurement_words_and_nothing_private(EV):
    reg = {"meta": {"arch": "sm_100a", "gpu": "B200", "silicon": "B200", "schema_sha": "9c72b4aae2cb1186",
                    "date": "2026-07-25", "method": "m", "driver": "d",
                    "experiment": "E0000", "producer": "private/tool.py", "rekey": {}}}
    assert EV._legality_meta(reg) == {"arch": "sm_100a", "gpu": "B200", "silicon": "B200",
                                      "schema_sha": "9c72b4aae2cb1186", "date": "2026-07-25",
                                      "method": "m", "driver": "d"}


def test_the_sidecar_names_no_experiment_or_path():
    text = (ISA / "viewer" / "server" / "legality_evidence.json").read_text()
    for word in ("experiment", "producer", "E0", "measured/", "/Users", "/home"):
        assert word not in text, word
    assert set(json.loads(text)["archs"]) == set(SHIPPED)


def test_a_corrected_or_removed_sidecar_reaches_the_cached_legality_answer(EV, tmp_path, monkeypatch):
    """The answer carries the sidecar's date, method and driver, so the cache keys on the sidecar too."""
    sidecar = tmp_path / "legality_evidence.json"
    shutil.copy(ISA / "viewer" / "server" / "legality_evidence.json", sidecar)
    monkeypatch.setattr(EV, "LEGALITY_EVIDENCE", str(sidecar))
    app = SimpleNamespace(
        cfg=SimpleNamespace(silicon_legality=None), arch="sm_100a", schemas_dir=str(SCHEMAS),
        arch_paths={"sm_100a": str(SCHEMAS / "sm_100a" / "schema.json")},
        evidence=SimpleNamespace(legality=SimpleNamespace(lock=threading.RLock(), store={}, version=0)))
    date = json.loads(sidecar.read_text())["archs"]["sm_100a"]["date"]
    assert EV._legality(app, "sm_100a")["meta"]["date"] == date
    sidecar.unlink()                                   # the sidecar withdrawn
    assert "date" not in EV._legality(app, "sm_100a")["meta"]

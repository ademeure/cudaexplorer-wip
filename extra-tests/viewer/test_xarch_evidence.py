"""The cross-architecture verdicts on Compare ISA Versions: the server serves them only while they bind
the served schemas, the shipped files do bind them, and the rebind tool keeps only what it checked."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ISA = Path(__file__).resolve().parents[2] / "sass-isa"
SCHEMAS = ISA / "schemas"
ARCHES = ("sm_100a", "sm_120a")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def EV(monkeypatch):
    for p in (ISA, ISA / "tools"):
        monkeypatch.syspath_prepend(str(p))
    from viewer.server import evidence
    return evidence


def _app(EV, root: Path):
    for arch in ARCHES:
        (root / arch).mkdir()
        (root / arch / "schema.json").write_text(json.dumps({"arch": arch, "variants": {}}))
    app = SimpleNamespace(schemas_dir=str(root), arch_paths={a: str(root / a / "schema.json") for a in ARCHES},
                          arch="sm_100a", schema_sha256=_sha(root / "sm_100a" / "schema.json"))
    app.evidence = SimpleNamespace(xarch_adj=EV.LRU(1), xarch_adj_lock=EV.threading.Lock(), file_sha=EV.FileMemo(64))
    return app


def _touch(path: Path, text: str):
    path.write_text(text)
    os.utime(path, ns=(time.time_ns(), time.time_ns()))  # The identity caches key on mtime and size.


def test_missing_files_are_unavailable_without_naming_a_path(EV, tmp_path):
    app = _app(EV, tmp_path)
    for api in (EV.api_xarch_verdicts, EV.api_xarch_adjudication, EV.api_modifier_xarch_evidence):
        r = api(app, "")
        assert r["available"] is False and str(tmp_path) not in json.dumps(r)


def test_adjudication_rows_bind_every_arch_they_name(EV, tmp_path):
    app = _app(EV, tmp_path)
    shas = {a: _sha(tmp_path / a / "schema.json") for a in ARCHES}
    row = {"kind": "combos", "opcode": "F2FP", "token": "A.B", "have": ["sm_100a"], "missing": "sm_120a",
           "verdict": "COVERED", "schema_sha256": shas}
    unbound = dict(row, schema_sha256={"sm_100a": shas["sm_100a"]})  # The missing side is not bound.
    _touch(tmp_path / "xarch_adjudication.json", json.dumps({"_meta": {"schema_sha256": shas}, "rows": [row, unbound]}))
    r = EV.api_xarch_adjudication(app, "")
    assert r["available"] and r["stale"] == {a: False for a in ARCHES}
    assert [x["verdict"] for x in r["rows"]] == ["COVERED"] and r["dropped_stale_rows"] == 1
    _touch(tmp_path / "sm_120a" / "schema.json", json.dumps({"arch": "sm_120a", "variants": {"x": {}}}))
    r = EV.api_xarch_adjudication(app, "")
    assert r["stale"]["sm_120a"] and r["rows"] == [], "a schema rewritten after the run withholds its rows"


def test_verdicts_are_withheld_whole_when_any_schema_changes(EV, tmp_path):
    app = _app(EV, tmp_path)
    shas = {a: _sha(tmp_path / a / "schema.json") for a in ARCHES}
    payload = {"_meta": {"arches": list(ARCHES), "schema_sha256": shas},
               "mnemonics": {"F2FP": {"sm_100a": {"status": "present"}, "sm_120a": {"status": "oracle_refuses"}}}}
    _touch(tmp_path / "xarch_verdicts.json", json.dumps(payload))
    assert EV.api_xarch_verdicts(app)["mnemonics"] == payload["mnemonics"]
    _touch(tmp_path / "sm_120a" / "schema.json", "{}")
    r = EV.api_xarch_verdicts(app)
    assert r["available"] is False and r["stale"]["sm_120a"] and "mnemonics" not in r


def test_a_primary_changed_on_disk_withholds_what_binds_it(EV, tmp_path):
    app = _app(EV, tmp_path)
    shas = {a: _sha(tmp_path / a / "schema.json") for a in ARCHES}
    _touch(tmp_path / "xarch_verdicts.json", json.dumps({"_meta": {"arches": list(ARCHES), "schema_sha256": shas},
                                                         "mnemonics": {}}))
    meta = {"schema_sha256": shas, "status": "complete"}
    _touch(tmp_path / "modifier_xarch_evidence.json", json.dumps({"_meta": meta, "claims": []}))
    assert EV.api_xarch_verdicts(app)["available"] and EV.api_modifier_xarch_evidence(app)["available"]
    _touch(tmp_path / "sm_100a" / "schema.json", "{}")   # the server still answers with its startup copy
    app.schema_sha256 = shas["sm_100a"]
    assert not EV.api_xarch_verdicts(app)["available"]
    assert not EV.api_modifier_xarch_evidence(app)["available"]


def test_the_shipped_verdicts_bind_the_shipped_schemas():
    shipped = sorted(d.name for d in SCHEMAS.iterdir() if (d / "schema.json").is_file())
    shas = {a: _sha(SCHEMAS / a / "schema.json") for a in shipped}
    verdicts = json.loads((SCHEMAS / "xarch_verdicts.json").read_text())
    assert verdicts["_meta"]["schema_sha256"] == shas
    assert set(verdicts["_meta"]["arches"]) == set(shipped)
    assert all(set(cells) == set(shipped) for cells in verdicts["mnemonics"].values())
    assert all(p["source_arch"] in shipped for cells in verdicts["mnemonics"].values()
               for cell in cells.values() for p in cell.get("probes", ()))
    assert verdicts["_meta"]["rebound"]["dropped_mnemonics"], "the check found real differences to drop"
    adjudication = json.loads((SCHEMAS / "xarch_adjudication.json").read_text())
    for row in adjudication["rows"]:
        assert row["schema_sha256"] == {a: shas[a] for a in set(row["have"]) | {row["missing"]}}


def test_rebind_keeps_only_unchanged_mnemonics_and_recomputes_from_shipped_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(ISA / "tools"))
    import rebind_xarch_evidence as R
    old = {"variants": {"A_1": {"base_name": "A", "operands": [1], "_gen1_provenance": {"x": 1}},
                        "B_1": {"base_name": "B", "operands": [1]}},
           "control_legality": {"source": "old", "format": "f"}, "_meta": {"arch": "X", "caps": 1}}
    new = {"variants": {"A_1": {"base_name": "A", "operands": [1]},
                        "B_1": {"base_name": "B", "operands": [1, 2]}},
           "control_legality": {"format": "f"}, "_meta": {"arch": "X"}}
    changed, top = R.compare(old, new)
    assert changed == {"B"} and top is False, "provenance is ignored, an operand change is not"
    probe = lambda arch, got: {"source_arch": arch, "target_mnemonic": got}
    assert R.recompute_status("A", [probe("sm_100a", None), probe("sm_999a", "C")])["status"] == "oracle_confirmed_not_present"
    assert R.recompute_status("A", [probe("sm_100a", None)])["status"] == "oracle_refuses"
    assert R.recompute_status("A", [])["status"] == "unprobed"
    data = {"_meta": {"schema_sha256": {"sm_100a": "o", "sm_120a": "o"}}, "mnemonics": {
        "A": {"sm_100a": {"status": "present"}, "sm_999a": {"status": "present"},
              "sm_120a": {"status": "oracle_confirmed_not_present", "source_arches": ["sm_100a", "sm_999a"],
                          "probes": [probe("sm_100a", None), probe("sm_999a", "C")]}},
        "B": {"sm_100a": {"status": "present"}, "sm_120a": {"status": "present"}},
        "V": {"sm_100a": {"status": "unprobed"}, "sm_999a": {"status": "present"}, "sm_120a": {"status": "unprobed"}}}}
    arches = ["sm_100a", "sm_120a"]
    out = R.rebind_verdicts(data, arches, {"sm_100a": {"B"}, "sm_120a": set()}, {a: "o" for a in arches},
                            {a: "n" for a in arches}, {})
    assert set(out["mnemonics"]) == {"A"}, "a changed mnemonic and one only an unshipped arch has are dropped"
    cell = out["mnemonics"]["A"]["sm_120a"]
    assert cell["status"] == "oracle_refuses" and cell["source_arches"] == ["sm_100a"]
    assert out["_meta"]["schema_sha256"] == {"sm_100a": "n", "sm_120a": "n"}
    with pytest.raises(SystemExit, match="not earned on"):
        R.rebind_verdicts(dict(data, _meta={"schema_sha256": {"sm_100a": "x", "sm_120a": "o"}}), arches,
                          {"sm_100a": set(), "sm_120a": set()}, {a: "o" for a in arches}, {a: "n" for a in arches}, {})
    # a mnemonic's modifier order is part of it
    old_s = dict(old, _modifier_order={"A": ["X", "Y"]})
    assert R.compare(old_s, dict(new, _modifier_order={"A": ["Y", "X"]}))[0] == {"A", "B"}
    assert R._mnemonic("printed: @P0 F2FP.F16.F32.PACK_AB R0, R0, R0") == "F2FP"
    assert R._mnemonic("MUFU.EX2 R24, R24;") == "MUFU" and R._mnemonic(None) == ""

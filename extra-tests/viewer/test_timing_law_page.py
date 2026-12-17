"""GET /api/timing_law and /api/timing_law_op (sass-isa/viewer/server/timing_law.py): every value of the
shipped law with the flattener's own fields, each value's evidence from timing/law_evidence.json while
that sidecar was cut for this law, and nothing in the evidence that points at records which do not ship."""
import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
ISA = ROOT / "sass-isa"


@pytest.fixture()
def page(monkeypatch):
    monkeypatch.syspath_prepend(str(ISA))
    from viewer.server import timing_law as TLW
    return TLW


def _app(TLW, repo_dir):
    app = SimpleNamespace(repo_dir=str(repo_dir))
    app.timing_law = TLW.State(app)
    return app


def test_rows_carry_the_flattener_fields_and_the_evidence(page):
    r = page.api_timing_law(_app(page, ISA), "arch=sm_120a")
    assert r["ok"], r.get("error")
    assert r["evidence"] == {"error": None}
    a = r["archs"]["sm_120a"]
    assert a["silicon"] and a["calibration"] and sum(a["statuses"].values()) == a["rows_n"]
    assert "rows" not in r["archs"]["sm_100a"], "rows only for the arch asked for"
    rows = a["rows"]
    assert any(x.get("source", {}).get("gpu") for x in rows), "the GPU a value was measured on"
    assert any(isinstance(x.get("noise"), int) for x in rows), "noise rounds are counted, not listed by record"
    assert any("holds" in x for x in rows) and any("unread" in x for x in rows), "the resolver's detail"
    assert any(sc.get("load_note") for sc in a["scopes"].values())


def test_the_evidence_names_no_unshipped_record():
    doc = json.loads((ISA / "timing" / "law_evidence.json").read_text())
    law = (ISA / "timing" / "law.json").read_bytes()
    assert doc["law_sha256"] == hashlib.sha256(law).hexdigest(), "rerun sass-isa/timing/law_evidence.py"
    assert set(doc["archs"]) <= set(json.loads(law)["archs"])
    text = json.dumps(doc)
    assert '"record"' not in text and '"note"' not in text
    assert not re.search(r"analysis/|experiments/|\bE\d{4}\b|KI-\d|\.py\b|\.md\b", text)
    # nor the internal names of measurement cells and harnesses
    assert not re.search(r"lanes? F\d|lane sets? i\d|\bo_(?:e2e|lsu)\b|\be2e\b|reuse120|set T\d|thaz|\brin\d*\b|lane r\d|lat_match_any|tma_ring", text)


def test_a_sidecar_cut_for_another_law_is_not_shown(page, tmp_path):
    (tmp_path / "timing").mkdir()
    for name in ("table.py", "resolve.py", "_timing_native.py", "cells.py", "contract.py", "identical.json",
                 "contract_positions.json", "law.json"):
        if (ISA / "timing" / name).exists():
            shutil.copy(ISA / "timing" / name, tmp_path / "timing" / name)
    (tmp_path / "schemas").symlink_to(ISA / "schemas")
    doc = json.loads((ISA / "timing" / "law_evidence.json").read_text())
    doc["law_sha256"] = "0" * 64
    (tmp_path / "timing" / "law_evidence.json").write_text(json.dumps(doc))
    r = page.api_timing_law(_app(page, tmp_path), "arch=sm_120a")
    assert r["ok"], r.get("error")
    assert "another law.json" in r["evidence"]["error"]
    assert not any("noise" in x for x in r["archs"]["sm_120a"]["rows"]), "the shipped law alone counts no noise rounds"


def test_the_op_reading_keeps_values_and_holds(page):
    r = page.api_timing_law_op(_app(page, ISA), "arch=sm_120a&op=LDGSTS")
    assert r["ok"], r.get("error")
    some = next(iter(r["rows"].values()))
    assert {"statuses", "values", "holds"} <= set(some)
    assert not page.api_timing_law_op(_app(page, ISA), "arch=../x&op=LDG")["ok"]

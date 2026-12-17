"""The Atlas's timing tooltips say which GPU measured a value, when and how, from timing/law_evidence.json,
and that evidence never changes a value or carries a record path."""
import json
from pathlib import Path

import pytest

ISA = Path(__file__).resolve().parents[2] / "sass-isa"


@pytest.fixture
def T(monkeypatch):
    for p in (ISA, ISA / "tools"):
        monkeypatch.syspath_prepend(str(p))
    import isa_atlas_timing
    return isa_atlas_timing


def test_the_evidence_adds_where_and_how_but_changes_no_value(T):
    R = T._timing_module()
    law = T._evidence_law(R)
    assert law is not None, "law_evidence.json should bind the shipped law.json"
    sourced = 0
    for arch in ("sm_89", "sm_100a", "sm_120a"):
        for op in ("FFMA", "IMAD", "LDG.E", "MUFU.EX2", "DFMA", "S2R"):
            plain, rich = R.resolve(arch, op), R.resolve(arch, op, path=law)
            assert set(plain) == set(rich)
            for k, f in rich.items():
                if isinstance(f, dict):
                    assert {x: v for x, v in f.items() if x != "source"} == \
                        {x: v for x, v in plain[k].items() if x != "source"}, (arch, op, k)
                    sourced += bool((f.get("source") or {}).get("gpu"))
    assert sourced > 20
    cadence = T._timing("sm_120a", "FFMA")["cadence"]
    assert cadence["source"]["gpu"].startswith("RTX PRO 6000") and cadence["source"]["method"]


def test_a_sidecar_cut_for_another_law_is_not_used(T, monkeypatch, tmp_path):
    other = tmp_path / "law_evidence.json"
    doc = json.loads(Path(T.TIMING_EVIDENCE).read_text())
    other.write_text(json.dumps(dict(doc, law_sha256="0" * 64)))
    monkeypatch.setattr(T, "TIMING_EVIDENCE", str(other))
    monkeypatch.setattr(T, "_EVIDENCE_LAW", {})
    assert T._evidence_law(T._timing_module()) is None


def test_the_page_gets_only_the_gpu_date_and_method(T):
    import isa_atlas_doc as D
    got = D._timing_values({"value": 4, "status": "measured", "note": "n",
                            "source": {"gpu": "B200", "date": "2026-10-10", "method": "m", "record": "lab/x.json"}})
    assert got == {"value": 4, "status": "measured", "source": {"gpu": "B200", "date": "2026-10-10", "method": "m"}}


def test_law_paths_with_dotted_keys_find_their_node(T):
    entry = {"forward": {"half_pairs": {"IADD3": {"short": 1}, "IADD3.X|IMAD.WIDE|h1": {"v": 1}}},
             "pipe_map": {"rules": [{"forms": ["F2F.F64", "F2F"]}, {"class": "misc"}], "_prov": {}}}
    assert T._law_node(entry, "forward.half_pairs.IADD3.X|IMAD.WIDE|h1") == ({"v": 1}, False), "the longest key"
    assert T._law_node(entry, "pipe_map[F2F.F64]") == ({"forms": ["F2F.F64", "F2F"]}, True), "a rule by first form"
    assert T._law_node(entry, "pipe_map[misc]")[0] == {"class": "misc"}
    assert T._law_node(entry, "pipe_map[NOPE]") == (None, False)


def test_an_instruction_gets_its_own_evidence_not_its_section_s(T):
    assert T._timing("sm_120a", "ELECT")["cadence"]["source"]["date"] == "2026-09-26/29"
    levels = T._timing("sm_120a", "LDG.E")["levels"]
    assert all((f or {}).get("source") for f in levels.values()), "load levels carry their evidence too"


def test_the_page_gets_where_a_pipe_label_comes_from_but_no_free_text(T):
    import isa_atlas_doc as D
    pv = {"basis": "inherited", "from_arch": "sm_103a", "assumed": True, "confirmed": False,
          "text": "fma assumed from sm_103a by NCU (E0000)", "method": "ncu", "evidence": "E0000"}
    got = D._timing_values({"pipe_label": {"value": "fma", "status": "inherited", "pipe_provenance": pv}})
    assert got["pipe_label"]["pipe_provenance"] == {"basis": "inherited", "from_arch": "sm_103a",
                                                    "assumed": True, "confirmed": False}


def test_the_served_atlas_carries_the_shipped_pipe_provenance(T):
    import isa_atlas_doc as D
    pv = D._timing_values(T._timing("sm_100a", "FFMA"))["pipe_label"].get("pipe_provenance")
    assert pv and set(pv) <= {"basis", "from_arch", "assumed", "confirmed"} and pv["basis"]

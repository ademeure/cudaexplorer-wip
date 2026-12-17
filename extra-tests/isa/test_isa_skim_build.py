"""isa_skim.py's builder, drift check and chapter verifier: the shipped skim.json is what the builder
makes from the schemas now, the doc gate refuses a documented illegal line, and the builder names the
pipes.json keys that no disassembled line can meet."""
from __future__ import annotations

import json

import pytest

import isa_skim

QMUL4_ILLEGAL = "QMUL4.E4M3x4.E2M1x4.E2M3x4|R,I,I"
QMUL4_LEGAL = "QMUL4.E4M3x4.E2M3x4.E2M1x4|R,I,I"


def test_the_shipped_skim_is_what_the_builder_makes_now():
    built = isa_skim.build_skim()
    path = isa_skim.default_skim_path()
    disk = json.loads(path.read_text(encoding="utf-8"))
    if built == disk:
        return
    parts = sorted(k for k in set(built) | set(disk) if built.get(k) != disk.get(k))
    ops = sorted(op for op in set(built["mnemonics"]) | set(disk.get("mnemonics") or {})
                 if built["mnemonics"].get(op) != (disk.get("mnemonics") or {}).get(op))
    named = ", ".join(ops[:12]) + (", ..." if len(ops) > 12 else "")
    pytest.fail(f"{path} is stale: its {', '.join(parts)} differ from a build now (mnemonics: {named or 'none'}). "
                "Rebuild it with sass-isa/tools/isa_skim.py --build, never by hand.")


def test_the_digest_cites_no_unreleased_arch():
    text = isa_skim.default_skim_path().read_text(encoding="utf-8")
    facts = isa_skim.default_facts_path().read_text(encoding="utf-8")
    assert "sm_107" not in text and "sm_107" not in facts


def _qmul4_skim() -> dict:
    entry = {"pipe": "alu", "exec_class": "alu", "cad": 2, "raw": 4, "rawx": 5, "reuse": None,
             "mods": ["E2M1X4", "E2M3X4", "E4M3X4"], "op_mods": [], "pre_mods": [], "forms": [], "sample": "",
             "variants": 1, "legality": {"n_tested": 2, "n_illegal": 1, "illegal_examples": [QMUL4_ILLEGAL],
                                         "legal_exceptions": [QMUL4_LEGAL]}}
    return {"schema": isa_skim.SCHEMA_VERSION, "arches": ["sm_100a"], "pair_edges": [],
            "mnemonics": {"QMUL4": {"family": "test", "desc": "test op", "formula": "",
                                    "arches": {"sm_100a": entry}}}}


def test_the_doc_check_refuses_a_documented_line_in_an_illegal_type_order():
    """--verify-doc and --check read legality through query_line, so a chapter that documents the
    illegal QMUL4 type order fails the doc gate, and the legal order passes."""
    skim = _qmul4_skim()

    def doc_errors(line):
        return isa_skim._verify_markdown_doc(skim, "doc.md", f"```sass\n{line} ; // sm_100a\n```\n", {})

    assert any("documented sm-illegal form" in e for e in doc_errors("QMUL4.E4M3X4.E2M1X4.E2M3X4 R0, 0x1, 0x2"))
    assert doc_errors("QMUL4.E4M3X4.E2M3X4.E2M1X4 R0, 0x1, 0x2") == []


def test_the_builder_names_the_pipes_json_keys_no_line_can_meet():
    """F2FP.F16.F32.PACK names a modifier no F2FP variant carries (the schema spells it PACK_AB), and
    BARRIER.SYNC an op no schema has, so neither ever shows on a line card, and --build lists both."""
    vrates = isa_skim._variant_rates_by_op({
        "F2FP.F16.F32.PACK": {"pipe": "pipe_alu", "peak_inst_per_sm_cy": 2.0},
        "F2FP.F16.F32.PACK_AB": {"pipe": "pipe_alu", "peak_inst_per_sm_cy": 2.0},
        "BARRIER.SYNC": {"pipe": "pipe_cbu", "peak_inst_per_sm_cy": None},
        "IMAD.WIDE": {"pipe": "pipe_fmaheavy", "peak_inst_per_sm_cy": 1.0},
        "IMAD.HI.X": {"pipe": "pipe_fmaheavy", "peak_inst_per_sm_cy": 1.0}})
    tokens = {"F2FP": [{"F16", "F32", "PACK_AB"}], "IMAD": [{"WIDE", "U32"}, {"HI", "U32"}, {"X"}]}
    assert isa_skim._unreadable_variant_keys(vrates, tokens) == [
        "pipes.json key BARRIER.SYNC meets no line: no BARRIER variant",
        "pipes.json key F2FP.F16.F32.PACK meets no line: no F2FP variant carries PACK",
        "pipes.json key IMAD.HI.X meets no line: no one IMAD variant carries HI, X together"]


def test_the_command_line_answers_an_op_query(capsys):
    assert isa_skim.main(["op", "FFMA", "--arch", "sm_100a", "--json"]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["kind"] == "op" and card["op"] == "FFMA" and card["present"]

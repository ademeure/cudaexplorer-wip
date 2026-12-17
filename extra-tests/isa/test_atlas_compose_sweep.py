"""tools/atlas_compose_sweep.py: the page's check, replayed (classify), and
one op swept end to end (IMAD on sm_103a: every pick the atlas offers over
its corpus examples, each composed line assembled in process).

The end-to-end case needs the `sass` binary (regen-rs/target/fast, or
$SASS_SERVE_BIN), nvdisasm and node; it skips, saying why, without them.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

_ISA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sass-isa")

import atlas_compose_sweep as SW


def _kinds(**by_text):
    return lambda t: by_text.get(t)


def test_before_the_check_a_failing_line_is_silent():
    e = {"line": "IMAD R2, R2, 0x1, R7", "picks": ["form IMAD_0824"]}
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x1, R7": "failed"}))[0] == "silent"
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x1, R7": "assembles"}))[0] == "assembles"
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x1, R7": "refusal"}))[0] == "refusal"


def test_a_checked_line_is_repaired_flagged_or_kept():
    e = {"line": "L", "ask": "L", "checkable": True, "repairs": [{"line": "R1"}, {"line": "R2"}]}
    assert SW.classify(e, _kinds(L="assembles")) == ("assembles", None, "L")
    assert SW.classify(e, _kinds(L="failed", R2="assembles")) == ("repaired", None, "R2")
    assert SW.classify(e, _kinds(L="failed")) == ("flagged", None, "L")
    # a refusal is never repaired away: settleLine tries repairs only for a plain failure
    assert SW.classify(e, _kinds(L="refusal", R1="assembles")) == ("refusal", None, "L")
    assert SW.classify(e, _kinds(L="infra")) == ("infra", None, "L")


def test_a_placeholder_is_fillable_or_not():
    e = {"line": "IMAD R2, R2, <B>, R7", "ask": "IMAD R2, R2, 0x80, R7", "checkable": True,
         "unfinished": True, "repairs": [{"line": "IMAD R2, RZ, 0x80, R7"}]}
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x80, R7": "assembles"})) == ("placeholder", "fillable", "IMAD R2, R2, 0x80, R7")
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x80, R7": "failed", "IMAD R2, RZ, 0x80, R7": "assembles"}))[:2] == ("placeholder", "fillable")
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x80, R7": "failed"}))[:2] == ("placeholder", "unfilled")
    # a placeholder with no value to try is not asked about, and the line
    # itself (which never parses) says nothing about filling it in
    assert SW.classify({**e, "checkable": False, "ask": None}, _kinds())[:2] == ("placeholder", "unchecked")
    assert SW.classify({**e, "checkable": False, "ask": None}, _kinds(**{e["line"]: "failed"}))[:2] == ("placeholder", "unchecked")
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x80, R7": "infra"}))[:2] == ("placeholder", "unchecked")
    assert SW.classify(e, _kinds(**{"IMAD R2, R2, 0x80, R7": "refusal"}))[:2] == ("placeholder", "refused")
    # a repair that hands a slot to the reader leaves the line unfinished
    f = {"line": "IMAD.U32 R7, RZ, RZ, RZ", "ask": "IMAD.U32 R7, RZ, RZ, RZ", "checkable": True,
         "repairs": [{"line": "IMAD.U32 R7, R64, RZ, RZ", "show": [["A", "<A>"]]}]}
    assert SW.classify(f, _kinds(**{"IMAD.U32 R7, RZ, RZ, RZ": "failed", "IMAD.U32 R7, R64, RZ, RZ": "assembles"}))[:2] == ("placeholder", "fillable")


def test_a_ready_line_that_rewrites_the_reader_is_caught():
    # 0x65 read as RZ, 0x1 swapped for 0x80, marked ready
    e = {"line": "IMAD.MOV.U32 R10, RZ, RZ, RZ", "ask": "IMAD.MOV.U32 R10, RZ, RZ, RZ", "checkable": True,
         "written": {"D": "R10", "A": "RZ", "B": "RZ", "C": "0x65"},
         "ops": [["D", "R10", "host"], ["A", "RZ", "host"], ["B", "RZ", "host"], ["C", "RZ", "sentinel"]], "repairs": []}
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}))[0] == "rewritten"
    f = {"line": "IMAD R10, R10, 0x1, R9", "ask": "IMAD R10, R10, 0x1, R9", "checkable": True,
         "written": {"D": "R10", "A": "R10", "B": "0x1", "C": "R9"},
         "ops": [["D", "R10", "host"], ["A", "R10", "host"], ["B", "0x1", "host"], ["C", "R9", "host"]],
         "repairs": [{"line": "IMAD R10, R10, 0x80, R9", "sub": [["B", "0x80", "IMAD"]], "show": [], "drop": []}]}
    assert SW.classify(f, _kinds(**{f["line"]: "failed", "IMAD R10, R10, 0x80, R9": "assembles"}))[0] == "rewritten"
    # the fix hands B back instead: a placeholder, never rewritten
    g = {**f, "repairs": [{"line": "IMAD R10, R10, 0x80, R9", "sub": [], "drop": [],
                           "show": [{"slot": "B", "text": "<B>", "trial": "0x80", "as": "value"}]}]}
    assert SW.classify(g, _kinds(**{f["line"]: "failed", "IMAD R10, R10, 0x80, R9": "assembles"}))[:2] == ("placeholder", "fillable")
    # a .reuse read off, and an optional operand left out, are no rewrite (the drop is counted as dropped)
    h = {**f, "written": {**f["written"], "A": "R10.reuse", "Ps": "P1"}, "repairs": [{"line": "L2", "sub": [], "show": [], "drop": ["Ps"]}],
         "ops": f["ops"] + [["Ps", "P1", "host"]]}
    assert SW.classify(h, _kinds(**{f["line"]: "failed", "L2": "assembles"}))[0] == "dropped"
    h2 = {**h, "written": {**f["written"], "A": "R10.reuse"}, "ops": f["ops"], "repairs": [{"line": "L2", "sub": [], "show": [], "drop": []}]}
    assert SW.classify(h2, _kinds(**{f["line"]: "failed", "L2": "assembles"}))[0] == "repaired"


def test_a_source_carried_by_order_is_no_rewrite():
    # PACK_AB's sources B, C land on UNPACK_B's A, B (filled[].moved, said on the page)
    e = {"line": "F2FP.F16.E4M3.UNPACK_B R0, RZ, R8", "ask": "F2FP.F16.E4M3.UNPACK_B R0, RZ, R8", "checkable": True,
         "written": {"D": "R0", "B": "RZ", "C": "R8"},
         "ops": [["D", "R0", "host"], ["A", "RZ", "host"], ["B", "R8", "host"]],
         "filled": [{"slot": "A", "text": "RZ", "moved": "B"}, {"slot": "B", "text": "R8", "moved": "C"}], "repairs": []}
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}))[0] == "assembles"
    # without the move said, the same line is a rewrite (the positive control)
    f = {**e, "filled": []}
    assert SW.classify(f, _kinds(**{e["line"]: "assembles"}))[0] == "rewritten"


def test_a_ready_line_without_an_operand_the_reader_wrote_is_dropped():
    # a drop of a reader-written operand is counted apart, never as repaired
    e = {"line": "IADD3 R1, R2, R3, R4, P1", "ask": "IADD3 R1, R2, R3, R4, P1", "checkable": True,
         "written": {"D": "R1", "A": "R2", "B": "R3", "C": "R4", "Ps": "P1"}, "dropped": [],
         "ops": [["D", "R1", "host"], ["A", "R2", "host"], ["B", "R3", "host"], ["C", "R4", "host"], ["Ps", "P1", "host"]],
         "repairs": [{"line": "IADD3 R1, R2, R3, R4", "sub": [], "show": [], "drop": ["Ps"]}]}
    assert SW.classify(e, _kinds(**{e["line"]: "failed", "IADD3 R1, R2, R3, R4": "assembles"}))[0] == "dropped"
    # composeLine's own drop (the form has no such slot) too, even as the line opens
    f = {"line": "F2FP.TF32.F32.PACK_B R6, RZ", "ask": "F2FP.TF32.F32.PACK_B R6, RZ", "checkable": True,
         "written": {"D": "R6", "A": "RZ"}, "dropped": [{"slot": "B", "text": "R2", "why": "this form has no B"}],
         "ops": [["D", "R6", "host"], ["A", "RZ", "host"]], "repairs": []}
    assert SW.classify(f, _kinds(**{f["line"]: "assembles"}))[0] == "dropped"


def test_a_read_slot_given_a_value_nobody_wrote_is_caught():
    # ISETP.EQ.U32.OR's Ps took the form sample's PT ('OR true'); the head's own rows print P3
    e = {"line": "ISETP.EQ.U32.OR P0, PT, R3, 0x8, PT", "ask": "ISETP.EQ.U32.OR P0, PT, R3, 0x8, PT", "checkable": True,
         "written": {"Pd": "P0", "Pd2": "PT", "A": "R3", "B": "0x8"}, "reads": ["A", "B", "Ps"],
         "ops": [["Pd", "P0", "host"], ["Pd2", "PT", "host"], ["A", "R3", "host"], ["B", "0x8", "host"], ["Ps", "PT", "sentinel"]],
         "filled": [{"slot": "Ps", "text": "PT", "sentinel": True, "src": "print"}], "repairs": []}
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}))[0] == "rewritten"
    # nor from the head's own rows: a read slot's sentinel is a value nobody chose (sass_rw found ATOMS.EXCH's B so)
    assert SW.classify({**e, "filled": [{"slot": "Ps", "text": "PT", "sentinel": True, "src": "rows"}]},
                       _kinds(**{e["line"]: "assembles"}))[0] == "rewritten"
    # a written-to slot's sentinel discards an output nobody had: no rewrite
    f = {**e, "reads": ["A", "B"], "filled": [{"slot": "Ps", "text": "PT", "sentinel": True, "src": "print"}]}
    assert SW.classify(f, _kinds(**{e["line"]: "assembles"}))[0] == "assembles"


def test_the_assemblers_spelling_that_puts_a_value_in_a_read_slot():
    # IADD.X R0, R5, R3 assembles, read back as ..., PT (a carry-in nobody chose)
    e = {"line": "IADD.X R0, R5, R3", "ask": "IADD.X R0, R5, R3", "checkable": True, "written": {"D": "R0", "A": "R5", "B": "R3"},
         "ops": [["D", "R0", "host"], ["A", "R5", "host"], ["B", "R3", "host"]], "repairs": [], "echoAware": True}
    echo = {"IADD.X R0, R5, R3": {"hand": ["Ps"]}}.get
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}), echo_of=echo)[:2] == ("placeholder", "fillable"), "the page hands Ps back"
    assert SW.classify({**e, "echoAware": False}, _kinds(**{e["line"]: "assembles"}), echo_of=echo)[0] == "rewritten", \
        "a page that does not read the echo goes out ready"
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}), echo_of={"IADD.X R0, R5, R3": {"hand": []}}.get)[0] == "assembles", \
        "a slot only written to changes nothing"
    # a repair that rewrites the reader stays rewritten, whatever the echo adds
    f = {**e, "ask": "IADD.X R0, R1, R3", "line": "IADD.X R0, R1, R3", "written": {"D": "R0", "A": "R1", "B": "R3"},
         "ops": [["D", "R0", "host"], ["A", "R1", "host"], ["B", "R3", "host"]],
         "repairs": [{"line": "IADD.X R0, R2, R3", "sub": [["A", "R2", "X"]], "show": [], "drop": []}]}
    assert SW.classify(f, _kinds(**{"IADD.X R0, R1, R3": "failed", "IADD.X R0, R2, R3": "assembles"}),
                       echo_of={"IADD.X R0, R2, R3": {"hand": ["Ps"]}}.get)[0] == "rewritten"
    # read otherwise with nothing to hand back: the page says it does not stand (flagged)
    assert SW.classify(e, _kinds(**{e["line"]: "assembles"}), echo_of={"IADD.X R0, R5, R3": {"hand": [], "otherwise": True}}.get)[0] == "flagged"


def test_one_echo_per_composition_not_per_text():
    # The same text from other slots, kinds or reads is another composition, with its own echo
    e = {"kinds": {"D": "R", "A": "R"}, "reads": ["A"]}
    k = SW._echo_key("X R1, R2", {"D": "R1", "A": "R2"}, e)
    assert k == SW._echo_key("X R1, R2", {"A": "R2", "D": "R1"}, dict(e))
    assert k != SW._echo_key("X R1, R2", {"D": "R1", "B": "R2"}, e)
    assert k != SW._echo_key("X R1, R2", {"D": "R1", "A": "R2"}, {**e, "reads": []})
    assert k != SW._echo_key("X R1, R2", {"D": "R1", "A": "R2"}, {**e, "kinds": {"D": "R", "A": "UR"}})


def test_an_elision_refusal_tries_only_a_repair_that_puts_an_operand_in():
    e = {"line": "L", "ask": "L", "checkable": True, "written": {}, "ops": [],
         "repairs": [{"line": "R1", "sub": [], "show": [], "drop": []},
                     {"line": "R2", "sub": [], "show": [{"slot": "Ps", "text": "<Ps>", "trial": "P1", "as": "add"}], "drop": [], "add": True}]}
    kinds = _kinds(L="refusal", R1="assembles", R2="assembles")
    assert SW.classify(e, kinds, lambda t: "ElidedWordError" if t == "L" else None)[:3] == ("placeholder", "fillable", "R2")
    assert SW.classify(e, kinds, lambda t: "ReservedFieldError" if t == "L" else None)[0] == "refusal"


def _can_sweep():
    """Why the end-to-end sweep cannot run here, or None: the assembler's
    `sass` binary (its resident oracle asks nvdisasm when coverage escalates),
    node and nvdisasm."""
    try:
        import sass_client
    except Exception as e:                      # pragma: no cover - import layout
        return f"tools/sass_client.py does not import: {e}"
    try:
        if not os.path.isfile(sass_client.SASS_BIN):
            return f"the `sass` binary is not built ({sass_client.SASS_BIN})"
    except Exception as e:                      # rsi_core.paths.Unresolved: no build to find
        return f"the `sass` binary is not built: {e}"
    if not shutil.which("node"):
        return "node is not on PATH"
    if not (shutil.which("nvdisasm") or os.environ.get("NVDISASM") or os.path.isfile("/usr/local/cuda/bin/nvdisasm")):
        return "nvdisasm is not reachable"
    return None


def _sweep(*extra):
    p = subprocess.run([sys.executable, os.path.join(_ISA, "tools", "atlas_compose_sweep.py"), "--one",
                        "--arch", "sm_103a", "--ops", "IMAD", "--top", "5", *extra],
                       capture_output=True, text=True, timeout=600, check=False)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout)
    if r["classes"]["infra"]:
        pytest.skip(f"the oracle did not answer for {r['classes']['infra']} lines here: no verdict is worth reading")
    return r


def test_imad_on_sm_103a_every_composed_line_assembles_or_says_so():
    why = _can_sweep()
    if why:
        pytest.skip(why)
    r = _sweep()
    c, s = r["classes"], r["stats"]
    # The shipped corpus's IMAD examples on sm_103a compose about 150 lines.
    assert r["total"] >= 120, r
    assert s.get("harness_errors", 0) == 0, r["top"]
    assert c["silent"] == 0, r["top"]
    assert c["rewritten"] == 0, [t for t in r["top"] if t["class"] == "rewritten"]
    assert s.get("placeholder_assembles", 0) == 0, "a placeholder the assembler reads as a value"
    assert c["placeholder"] > 0 and c["assembles"] > 0, c


def test_the_sweep_reports_a_line_that_is_shown_ready_but_does_not_assemble():
    """The positive control for silent lines: one composed line is given operands its head has no
    slot for and shown as ready, as a page without its check would show it. The sweep must count
    it as silent."""
    why = _can_sweep()
    if why:
        pytest.skip(why)
    r = _sweep("--plant-silent")
    assert r["classes"]["silent"] == 1, r["classes"]

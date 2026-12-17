"""Unit tests for ``scripts/splitq.py`` — the split-quality instrument."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys

_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "studio", "kernelscope", "scripts")
_spec = importlib.util.spec_from_file_location(
    "splitq", os.path.join(_SCRIPTS, "splitq.py"))
splitq = importlib.util.module_from_spec(_spec)
sys.modules["splitq"] = splitq
_spec.loader.exec_module(splitq)


def test_join_key_matches_pipelines_line_to_part():
    # pipeline.py: (basename(file or main), logical_line or out_line)
    assert splitq._key({"file": "sub/dir/k.cu", "out_line": 7,
                        "logical_line": 900001}, "main.cu") == ("k.cu", 900001)
    # logical_line 0 (never set) falls back to the physical line
    assert splitq._key({"file": "", "out_line": 7, "logical_line": 0},
                       "main.cu") == ("main.cu", 7)


def test_line_directive_simulation():
    src = (b"a\n"                 # phys 1 -> logical 1
           b"b\n"                 # phys 2 -> logical 2
           b"#line 900000\n"      # resets
           b"t0\n"                # phys 4 -> logical 900000
           b"t1\n"                # phys 5 -> logical 900001
           b"#line 3\n"
           b"c\n")                # phys 7 -> logical 3
    m = splitq._logical_to_physical(src, "main.cu")
    assert m[("main.cu", 1)] == [1] and m[("main.cu", 2)] == [2]
    assert m[("main.cu", 900000)] == [4] and m[("main.cu", 900001)] == [5]
    assert m[("main.cu", 3)] == [7]


def test_a_logical_line_is_meaningless_without_its_file():
    """Two blocks reset to 10 in DIFFERENT files."""
    src = (b'#line 10 "a.h"\n'
           b"x\n"                 # phys 2 -> a.h:10
           b"y\n"                 # phys 3 -> a.h:11
           b'#line 10 "b.h"\n'
           b"z\n"                 # phys 5 -> b.h:10
           b"#line 40\n"          # no file: the domain STAYS b.h
           b"w\n")                # phys 7 -> b.h:40
    m = splitq._logical_to_physical(src, "main.cu")
    assert m[("a.h", 10)] == [2], m
    assert m[("a.h", 11)] == [3]
    assert m[("b.h", 10)] == [5], "b.h:10 must not join a.h:10"
    assert m[("b.h", 40)] == [7], "a bare #line keeps the current file"
    assert ("a.h", 40) not in m


def test_the_gnu_line_marker_form_also_carries_its_file():
    """`# 10 "a.h"` is the form the preprocessor itself emits."""
    m = splitq._logical_to_physical(b'# 10 "a.h"\nx\n', "main.cu")
    assert m[("a.h", 10)] == [2], m


def test_lines_before_any_directive_belong_to_the_split_file():
    m = splitq._logical_to_physical(b"a\nb\n", "k.cu")
    assert m[("k.cu", 1)] == [1] and m[("k.cu", 2)] == [2]


def test_reason_classifies_the_four_pathologies():
    # P4: the work exists, it just attributes to a deeper inline frame
    # (a whole-call temp: forwarder whose op is the callee spelling)
    assert splitq._reason({"text": "fhfma(a, b, acc)", "op": "fhfma",
                           "_fwd": True}, 8) == "inlined_call"
    assert splitq._reason({"text": "a * b", "op": "*"}, 3) == "inlined_other"
    # P2: a bare builtin read given its own line
    assert splitq._reason({"text": "threadIdx.x", "op": "threadIdx.x",
                           "_fwd": True}, 0) == "builtin_read"
    # P1: the evaluation-order hoist of a plain local scalar (the hoist
    # stores the read verbatim in both op and text)
    assert splitq._reason({"text": "z", "op": "z", "_fwd": True},
                          0) == "bare_read_hoist"
    # everything the optimizer simply folded away
    assert splitq._reason({"text": "i + 1", "op": "+"}, 0) == "folded"


def test_buckets_partition_the_counts():
    assert [splitq._bucket(n) for n in (0, 1, 2, 3, 4, 5, 8, 9, 900)] == \
        ["0", "1", "2", "3", "4", "5-8", "5-8", "9+", "9+"]


def test_regions_picks_the_innermost_function():
    r = splitq._Regions([(1, 100, "outer"), (10, 20, "inner")])
    assert r.fns[r.at(15)][2] == "inner"
    assert r.fns[r.at(50)][2] == "outer"
    assert r.at(500) is None


def _fake(name, **kw):
    rec = {"name": name, "split_lines_live": 10, "split_lines_dead_code": 0,
           "temps": 10, "temps_per_nonblank_line": 0.5, "zero_sass": 5,
           "zero_sass_pct": 50.0, "zero_sass_chain": 4,
           "insns_per_split_line": 2.0, "sass_attributed_pct": 30.0,
           "clause_lines": 2, "clause_lines_zero_sass": 1,
           "max_temps_on_one_source_line": 3, "line_inflation": 2.0,
           "insns_on_clause_lines": 4,
           "histogram": {b: 0 for b, _, _ in splitq._BUCKETS},
           "histogram_chain": {b: 0 for b, _, _ in splitq._BUCKETS},
           "zero_reasons": {w: 1 for w in splitq._REASONS}}
    rec.update(kw)
    return rec


def test_compare_flags_direction_correctly(tmp_path):
    before = {"files": [_fake("a.cu")], "totals": _fake("T")}
    after = {"files": [_fake("a.cu", zero_sass=2, zero_sass_pct=20.0)],
             "totals": _fake("T", zero_sass=2, zero_sass_pct=20.0)}
    buf = io.StringIO()
    splitq.compare(before, after, out=buf)
    text = buf.getvalue()
    assert "ZERO-SASS %  <<< HEADLINE" in text
    # fewer zero-SASS lines is BETTER; the tool must say so unambiguously
    zero_row = [L for L in text.splitlines()
                if L.startswith("ZERO-SASS split lines")][0]
    assert "BETTER" in zero_row
    # and it must round-trip real JSON files
    b, a = tmp_path / "b.json", tmp_path / "a.json"
    b.write_text(json.dumps(before))
    a.write_text(json.dumps(after))
    assert splitq.main(["--compare", str(b), str(a)]) == 0

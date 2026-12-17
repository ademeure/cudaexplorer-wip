"""tools/stall/sched_rs_parity.py without its library, bundle or corpus.

The comparison runs on stand-ins: Spacing-like records, barrier hazards and Rust hazard dicts for the
hazard records, and words packed with rsi_core.ctrl for the control fields. A Rust kind, a Rust
provenance or a barrier rule the class tables do not know, like a Python kind they do not know, reads as
unclassified, which never agrees with the other side, so a new one gates parity in a run until the tables
give it a class. Python's hazard surface kinds are listed here by hand, because several modules build them.
"""
import hashlib
import json
import os
import random
import runpy
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsi_core import ctrl

import sched_rs_parity as parity

#: a build of build_id's form: a commit, a library and an engine
BUILD = "c" * 40 + "/" + "1" * 16 + "/" + "e" * 16

#: surface.Spacing's fields and barrier_rules.Hazard's, copied so this test imports neither
Spacing = namedtuple("Spacing", "family kind producer consumer reg spacing floor path unit hazard raw")
BarrierHazard = namedtuple("BarrierHazard", "rule kind i j reg bar spacing sev note")

#: every kind Python's hazard surface makes: verify_schedule's (with "-loop" for each of raw, waw and
#: war), the guard law's, the law windows', the TRY_ALLOC drain's and the LDGSTS fill rule's
PYTHON_KINDS = ("raw", "waw", "war", "raw-loop", "waw-loop", "war-loop", "guard", "bar", "path",
                "raw-law", "waw-law", "alloc-drain", "ldgsts-fill")
#: every kind of sass-verify's HazardKind that has a Python counterpart, with each provenance it is made with where
#: its class depends on it, and the kinds that have none, which are counted apart
RUST_KINDS = (("FixedRaw", ""), ("FixedWaw", ""), ("FixedWar", ""), ("EarlierLateReaderWar", ""), ("IssueFloor", ""),
              ("FlowBreak", ""), ("ScoreboardFixedLawRaw", ""), ("ScoreboardFixedLawWaw", ""),
              ("TryAllocUndrained", ""), ("Sm120aLdgstsUnfilled", ""),
              ("ScoreboardRaw", "scoreboard.S1"), ("ScoreboardRaw", "scoreboard.S1_unbarriered"),
              ("ScoreboardRaw", "barrier.S6"), ("ScoreboardRaw", "barrier.S7"),
              ("ScoreboardWaw", "scoreboard.S2"), ("ScoreboardWaw", "scoreboard.S2_unbarriered"),
              ("ScoreboardWar", "scoreboard.S3"), ("ScoreboardWar", "scoreboard.S3_unbarriered"),
              ("ExitLiveScoreboard", "scoreboard.D135_exit_uniform"), ("ExitLiveScoreboard", "barrier.X3.call"))
RUST_UNPAIRED_KINDS = ("ControlLegality", "OpaqueIndirectBranch", "ReuseCacheStaleWrite", "UnknownPairRefused",
                       "ScoreboardReuseBeforeDrain")


def spacing(kind, producer, consumer, reg="R1", sp=1, floor=4, family="verify", unit="stall"):
    return Spacing(family, kind, producer, consumer, reg, sp, floor, None, unit, None, None)


def barrier(rule, kind, i, j, reg="R1"):
    return BarrierHazard(rule, kind, i, j, reg, -1, 1, "HAZ", "")


def rust(kind, prod, cons, cell="R1", observed=1, required=4, provenance="SiliconLaw", loop=False):
    return {"kind": kind, "prod_pc": prod, "cons_pc": cons, "cell": cell, "observed": observed,
            "required": required, "provenance": provenance, "loop_carried": loop}


def compare(surface, barriers, hazards):
    return parity.compare(parity.python_records(surface, barriers), parity.rust_records(hazards))


# --- the class tables ------------------------------------------------------------------------------

def test_every_rust_kind_has_a_class_by_its_provenance_where_one_kind_holds_several():
    for kind, provenance in RUST_KINDS:
        assert parity.rust_class(kind, provenance) not in (parity.UNCLASSIFIED, parity.UNPAIRED), (kind, provenance)
    for kind in RUST_UNPAIRED_KINDS:
        assert parity.rust_class(kind, "") == parity.UNPAIRED, kind
    assert parity.rust_class("FixedRaw", "SiliconLaw") == "raw"
    assert parity.rust_class("ScoreboardRaw", "scoreboard.S1_unbarriered") == "sb-raw"
    assert parity.rust_class("ScoreboardRaw", "barrier.S7") == "sb-S7"
    assert parity.rust_class("ExitLiveScoreboard", "barrier.X3.call") == "sb-X3"


def test_a_kind_provenance_or_rule_the_tables_do_not_know_is_a_disagreement_that_gates():
    """Each record is paired with a record of the other side at its rows that would agree with it if its class
    were known: a Python kind and a Rust kind the tables do not know, a barrier rule they do not know, and a Rust
    provenance a known kind has never had. Each is a disagreement of its side, never an agreement, so a kind Rust
    or Python adds, or a rule the barrier verifier adds, fails parity in a run until the tables give it a class.
    (Two unknowns at the same rows never agree either: see the records test below.)"""
    # the made-up names, which the tables must not know for the pairs below to mean anything
    assert {parity.python_class("raw-new"), parity.rust_class("NewKind", "SiliconLaw"),
            parity.barrier_class("U1", "undercover-raw"),
            parity.rust_class("ExitLiveScoreboard", "barrier.X9")} == {parity.UNCLASSIFIED}
    out = compare([spacing("raw-new", 1, 5), spacing("raw", 2, 6), spacing("waw", 4, 7)],
                  [barrier("U1", "undercover-raw", 14, 13, reg="R8"), barrier("X3", "call-unresolved", 15, -1, reg="")],
                  [rust("FixedRaw", 1, 5), rust("NewKind", 2, 6), rust("FixedWaw", 4, 7),
                   rust("ScoreboardRaw", 13, 14, cell="R8", provenance="scoreboard.S1"),
                   rust("ExitLiveScoreboard", 3, 15, cell="R4", provenance="barrier.X9")])
    assert out["agreed"] == {"waw = FixedWaw": 1}
    assert out["py_only"] == {"raw-new": 1, "raw": 1, "U1 undercover-raw": 1, "X3 call-unresolved": 1}
    assert out["rs_only"] == {"FixedRaw": 1, "NewKind": 1, "ScoreboardRaw": 1, "ExitLiveScoreboard": 1}
    gate = parity.summarize([kernel_row("k", m1={name: out[name] for name in ("agreed", "py_only", "rs_only")})])[
        ("sm_100a", "conservative")][0]
    assert (gate["m1 python only"], gate["m1 rust only"]) == (4, 4) and not parity.is_clean(gate)


def test_every_python_kind_has_a_class_and_each_barrier_rule_and_kind_its_own():
    for kind in PYTHON_KINDS:
        assert parity.python_class(kind) != parity.UNCLASSIFIED, kind
    for rule, kind in (("S1", "raw"), ("S1", "raw-nosb"), ("S1", "waw"), ("S1", "waw-nosb"),
                       ("S4", "war"), ("S4", "war-nosb"), ("S1", "exit-uniform"),
                       ("S1", "exit-uniform-nosb"), ("X3", "call-unresolved"), ("S6", "guarded-depbar")):
        assert parity.barrier_class(rule, kind) != parity.UNCLASSIFIED, (rule, kind)
    assert parity.barrier_class("S1", "new-kind") == parity.UNCLASSIFIED


def test_importing_the_tool_loads_only_the_standard_library_and_rsi_core_and_leaves_sys_path_as_it_was(tmp_path):
    """So this test imports it without the bundle or the library, and the import edits no sys.path: it runs from tools/stall, as the other tools do. A fresh interpreter with no site hooks (-S), in an
    empty folder, loads the tool from its file with sys.path a tuple, so an edit in place raises and a replacement
    left in place shows. It does so twice: with only rsi_core's folder on its path, where an edit that "if HERE not
    in sys.path" guards raises too, and with this test's own path, where a module the tool imports only if it can
    (try, except ImportError) loads and shows. The run(), main() and summary tests hold sys.path as a tuple too."""
    probe = ("import importlib.util, json, sys\n"
             "sys.path = frozen = tuple(sys.path)\n"
             "loaded = set(sys.modules)\n"
             "spec = importlib.util.spec_from_file_location('sched_rs_parity', sys.argv[1])\n"
             "tool = sys.modules['sched_rs_parity'] = importlib.util.module_from_spec(spec)\n"
             "spec.loader.exec_module(tool)\n"
             "new = {name.split('.')[0] for name in set(sys.modules) - loaded}\n"
             "print(json.dumps([sorted(new - set(sys.stdlib_module_names)), sys.path is frozen]))\n")
    rsi_core_home = os.path.dirname(os.path.dirname(os.path.realpath(ctrl.__file__)))
    own_path = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
    for path in (rsi_core_home, own_path):
        done = subprocess.run([sys.executable, "-S", "-c", probe, parity.__file__], cwd=tmp_path,
                              env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == [["rsi_core", "sched_rs_parity"], True], path


# --- Measure 1: records against records ------------------------------------------------------------

def test_records_pair_by_class_and_rows_whatever_their_register():
    """Two Python records that differ only in register are one key, which Rust's record agrees with.
    A key on one side only counts under its kind, and an unknown kind never agrees, even with an
    unknown kind of the other side at the same rows."""
    out = compare([spacing("raw", 1, 5, reg="R2", sp=3, floor=6), spacing("raw", 1, 5, reg="R3", sp=3, floor=6),
                   spacing("waw", 4, 6)],
                  [barrier("U1", "undercover-raw", 14, 1)],
                  [rust("FixedRaw", 1, 5, cell="R2", observed=3, required=6), rust("FixedWar", 20, 21),
                   rust("NewKind", 1, 14)])
    assert (out["py_n"], out["rs_n"]) == (4, 3)
    assert out["agreed"] == {"raw = FixedRaw": 1}
    assert out["py_only"] == {"waw": 1, "U1 undercover-raw": 1}
    assert out["rs_only"] == {"FixedWar": 1, "NewKind": 1}
    assert sorted((row[0], row[4]) for row in out["disagreements"]) == [
        ("py", "U1 undercover-raw"), ("py", "waw"), ("rs", "FixedWar"), ("rs", "NewKind")]
    assert ["py", "waw", 4, 6, "waw", "R1", 1, 4, "verify"] in out["disagreements"]
    assert out["spacing"] == {"eq": 1, "rs_lower": 0, "rs_higher": 0}


def test_classes_one_side_has_no_producer_for_are_keyed_without_it():
    """ldgsts-fill, S6, S7 and X3 drop the producer: Python's exact-mode fill record and its S7 and X3
    records name none. Other scoreboard classes keep it, so a different producer disagrees."""
    out = compare([spacing("ldgsts-fill", None, 8, reg="", sp=0, floor=1)],
                  [barrier("S7", "fast-wait", 10, 4, reg=""), barrier("X3", "call-unresolved", 15, -1, reg=""),
                   barrier("S1", "raw", 12, 11, reg="R8")],
                  [rust("Sm120aLdgstsUnfilled", 2, 8, cell="", observed=0, required=1, provenance="sm120a.ldgsts_fill"),
                   rust("ScoreboardRaw", None, 10, cell="SB4", observed=0, required=2, provenance="barrier.S7"),
                   rust("ExitLiveScoreboard", 3, 15, cell="R4", provenance="barrier.X3.call"),
                   rust("ExitLiveScoreboard", 4, 15, cell="R5", provenance="barrier.X3.call"),
                   rust("ScoreboardRaw", 10, 12, cell="R8", provenance="scoreboard.S1")])
    assert out["agreed"] == {"ldgsts-fill = Sm120aLdgstsUnfilled": 1, "S7 fast-wait = ScoreboardRaw": 1,
                             "X3 call-unresolved = ExitLiveScoreboard": 1}
    assert out["py_only"] == {"S1 raw": 1}
    assert out["rs_only"] == {"ScoreboardRaw": 1}
    assert out["spacing"] == out["floor"] == {"eq": 0, "rs_lower": 0, "rs_higher": 0}


def test_spacing_floor_and_loop_flags_of_agreed_keys():
    """Each side's worst deficit stands for a collapsed key; spacings past 64 are compared without
    clamping now that Rust scales its window horizons to the timing tables; the loop flags differ
    where only one side calls the pair loop-carried. A guard record (issue unit) and a scoreboard
    record (flag-valued on the Rust side) are compared by presence only, and Rust's loop flag on a
    scoreboard record is no loop difference."""
    out = compare([spacing("raw", 1, 5, reg="R2", sp=3, floor=6), spacing("raw", 1, 5, reg="R3", sp=4, floor=6),
                   spacing("raw-loop", 9, 2, reg="R4", sp=70, floor=72),
                   spacing("guard", 3, 7, reg="P0", sp=2, floor=13, family="guard", unit="issue")],
                  [barrier("S1", "raw-nosb", 12, 11, reg="R8")],
                  [rust("FixedRaw", 1, 5, cell="R2", observed=3, required=6),
                   rust("FixedRaw", 1, 5, cell="R3", observed=2, required=7),
                   rust("FixedRaw", 9, 2, cell="R4", observed=70, required=72),
                   rust("FixedRaw", 3, 7, cell="P0", observed=2, required=13),
                   rust("ScoreboardRaw", 11, 12, cell="R8", observed=2, required=1,
                        provenance="scoreboard.S1_unbarriered", loop=True)])
    assert out["agreed"] == {"raw = FixedRaw": 1, "raw-loop = FixedRaw": 1, "guard = FixedRaw": 1,
                             "S1 raw-nosb = ScoreboardRaw": 1}
    assert out["py_only"] == out["rs_only"] == {}
    assert out["spacing"] == {"eq": 1, "rs_lower": 1, "rs_higher": 0}
    assert out["floor"] == {"eq": 1, "rs_lower": 0, "rs_higher": 1}
    assert out["loop_flag_differs"] == 1
    assert out["key_disagreements"] == [["raw", 1, 5, "spacing", 3, 2], ["raw", 1, 5, "floor", 6, 7],
                                        ["raw", 9, 2, "loop", True, False]]


def test_unpaired_kinds_are_counted_in_their_own_block():
    out = compare([spacing("path", None, 0, reg="", sp=0, floor=1)],
                  [barrier("X2", "wait-idle", 13, -1, reg="")],
                  [rust("OpaqueIndirectBranch", None, 30, cell="", observed=0, required=1,
                        provenance="cfg.opaque_indirect")])
    assert out["unpaired"] == {"py": {"path": 1, "X2 wait-idle": 1}, "rs": {"OpaqueIndirectBranch": 1}}
    assert out["agreed"] == out["py_only"] == out["rs_only"] == {}
    assert len(out["unpaired_records"]) == 3 and out["disagreements"] == []


def test_transfer_unresolved_maps_to_sb_x3():
    assert parity.rust_class("ExitLiveScoreboard", "barrier.X3.transfer-unresolved") == "sb-X3"


# --- Measure 2: control fields ---------------------------------------------------------------------

def word(stall=1, yld=1, wbar=7, rbar=7, wait=0, reuse=0):
    return ctrl.pack({"stall": stall, "yield": yld, "wbar": wbar, "rbar": rbar, "wait": wait, "reuse": reuse},
                     0x1234)


def test_control_fields_body_and_padding_apart():
    """Three body rows and one padding row. The fields are raw (yield 1 keeps issuing, a barrier 7 is
    none), a wait compares by popcount (0b100 against 0b011 is Rust higher, though 3 < 4), two barriers
    set to different indices agree on presence only, and a bit outside the control word (0 or 126) is a
    noncontrol change of the side that flipped it."""
    nv = [word(stall=4), word(stall=2), word(stall=5), word(stall=15)]
    py = [word(stall=4), word(stall=2, rbar=3, wait=0b100), word(stall=5, wbar=1),
          word(stall=15, yld=0) ^ (1 << 126)]
    rs = [word(stall=2, yld=0), word(stall=2, wbar=2, rbar=3, wait=0b011, reuse=0b1), word(stall=6, wbar=2) ^ 1,
          word(stall=0, yld=0)]
    out = parity.compare_fields(nv, py, rs, padding=1)
    assert out["noncontrol_changed"] == {"py": {"body": 0, "padding": 1}, "rs": {"body": 1, "padding": 0}}
    body, pad = out["fields"]["body"], out["fields"]["padding"]
    assert body == {"rows": 3,
                    "stall": {"eq": 1, "rs_lower": 1, "rs_higher": 1},
                    "stall_sum": {"nv": 11, "py": 11, "rs": 10},
                    "yield": {"eq": 2, "py1_rs0": 1, "py0_rs1": 0},
                    "wbar": {"eq": 2, "py_only": 0, "rs_only": 1, "same_index": 0},
                    "rbar": {"eq": 3, "py_only": 0, "rs_only": 0, "same_index": 1},
                    "wait": {"eq": 2, "rs_lower": 0, "rs_higher": 1},
                    "reuse": {"eq": 2, "py_only": 0, "rs_only": 1}}
    assert pad["rows"] == 1 and pad["stall"] == {"eq": 0, "rs_lower": 1, "rs_higher": 0}
    assert pad["stall_sum"] == {"nv": 15, "py": 15, "rs": 0}
    # no fields unless both sides have words; each side's noncontrol count stands alone
    alone = parity.compare_fields(nv, py, None, padding=1)
    assert "fields" not in alone and alone["noncontrol_changed"] == {"py": {"body": 0, "padding": 1}}


def test_padding_is_the_trailing_run_of_nops():
    texts = ["IMAD R1, R2, R3, RZ ;", "@P0 NOP ;", "EXIT ;", "NOP ;", "NOP ;"]
    assert parity.padding_rows(texts) == 2
    assert parity.padding_rows(["NOP ;"] * 3) == 3
    assert parity.padding_rows(["EXIT ;"]) == parity.padding_rows([]) == 0


# --- the corpus and the harness --------------------------------------------------------------------

def kernel(name, arch="sm_100a", addrs=(0, 16, 32)):
    n = len(addrs)
    return {"arch": arch, "name": name, "addrs": list(addrs), "texts": ["NOP ;"] * n, "los": [0] * n,
            "his": [0] * n}


@pytest.mark.parametrize("kernels, why", [
    ([kernel("f", addrs=(0, 16, 48))], "not 16 * row"),
    ([kernel("f"), kernel("f")], "2 kernels named f for sm_100a"),
    ([kernel("f", arch="sm_90a"), kernel("g")], "0 kernels named f for sm_100a"),
])
def test_a_kernel_both_sides_cannot_read_row_for_row_is_an_error_row(tmp_path, monkeypatch, kernels, why):
    monkeypatch.setattr(parity, "load_cubin", lambda corpus, cubin: (kernels, None, b"\x7fELF"))
    row = {"id": "k", "arch": "sm_100a", "preset": "conservative", "cubin": "c.cubin", "function": "f",
           "rows": 3}
    parity.measure_kernel(None, str(tmp_path), row, str(tmp_path / "out.jsonl.current"))
    assert why in row["error"] and "m1" not in row


def test_the_one_kernel_of_its_arch_and_name_is_picked():
    f = kernel("f")
    assert parity.pick_kernel([kernel("g"), f, kernel("f", arch="sm_90a")], "SM100a", "f") == (f, None)
    # the corpus index files an sm_90 cubin's kernels under sm_90a, as rsi_core's aliases do
    f90 = kernel("f", arch="sm_90")
    assert parity.pick_kernel([kernel("f"), f90], "sm_90a", "f") == (f90, None)


def sweep_sample(index, arch, n, max_rows):
    """The seeded draw, with its corpus path an argument."""
    rows = []
    with open(index) as f:
        for line in f:
            k = json.loads(line)
            if k["n_sass"] <= max_rows:
                rows.append((k["id"], k["cubin"], k["function"], k["n_sass"]))
    rows.sort()
    return random.Random(f"{20261128}:{arch}").sample(rows, min(n, len(rows))), len(rows)


def test_the_draw_is_sweeps_for_the_same_seed_and_slice(tmp_path):
    index = tmp_path / "index" / "sm_100a" / "kernels.jsonl"
    index.parent.mkdir(parents=True)
    kernels = [{"id": f"k{i:03d}", "cubin": f"c{i % 7}.cubin", "function": f"f{i}", "n_sass": 10 + i}
               for i in range(60)]
    random.Random(1).shuffle(kernels)                # the index's own order must not matter
    index.write_text("".join(json.dumps(k) + "\n" for k in kernels))
    assert parity.SEED == 20261128
    for spec, max_rows, n, lo, hi in (("20", 10 ** 9, 20, 0, None), ("20:5:12", 10 ** 9, 20, 5, 12),
                                      ("20:15", 10 ** 9, 20, 15, None), ("100", 40, 100, 0, None)):
        assert parity.parse_draw(spec) == (n, lo, hi)
        expected, pool = sweep_sample(index, "sm_100a", n, max_rows)
        picked, got_pool = parity.draw(str(tmp_path), "sm_100a", n, max_rows)
        assert (picked[lo:hi], got_pool) == (expected[lo:hi], pool)
    # legs of one draw cut at the same bound neither overlap nor miss a kernel
    picked, _pool = parity.draw(str(tmp_path), "sm_100a", 20, 10 ** 9)
    legs = [parity.parse_draw(spec) for spec in ("20:0:7", "20:7:13", "20:13")]
    assert [k for _n, lo, hi in legs for k in picked[lo:hi]] == picked and len(picked) == 20


def test_a_leftover_current_row_is_killed_once_and_finished_ids_are_skipped(tmp_path):
    out = tmp_path / "out.jsonl"
    current = tmp_path / "out.jsonl.current"
    here = {"arch": "sm_100a", "preset": "conservative", "build": "B1"}
    out.write_text(json.dumps({"id": "a", **here}) + "\n" + json.dumps({"id": "b", **here}) + "\n")
    current.write_text(json.dumps({"id": "c", **here, "m1": {"py_n": 0}, "running": "m2"}))
    assert parity.resume(str(out), "sm_100a", "conservative", "B1") == {"a", "b", "c"}
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b", "c"]
    assert rows[2]["error"].startswith("killed during m2") and "running" not in rows[2]
    assert rows[2]["m1"] == {"py_n": 0} and not current.exists()
    assert parity.resume(str(out), "sm_100a", "conservative", "B1") == {"a", "b", "c"}
    # the .current of a kernel already written adds no row
    current.write_text(json.dumps({"id": "a", **here, "running": "m1"}))
    assert parity.resume(str(out), "sm_100a", "conservative", "B1") == {"a", "b", "c"}
    assert len(out.read_text().splitlines()) == 3
    # an OUT of another preset would skip this run's kernels by their ids, so it is refused
    with pytest.raises(SystemExit, match="its own OUT"):
        parity.resume(str(out), "sm_100a", "exact", "B1")
    # and so is one whose only kernel is the one a killed run of another preset was on
    out.write_text("")
    current.write_text(json.dumps({"id": "a", **here, "running": "m1"}))
    with pytest.raises(SystemExit, match="its own OUT"):
        parity.resume(str(out), "sm_100a", "exact", "B1")
    assert out.read_text() == "" and current.exists()
    # a killed run of another preset on a kernel OUT already holds is still that preset's kernel
    out.write_text(json.dumps({"id": "a", **here}) + "\n")
    current.write_text(json.dumps({"id": "a", "arch": "sm_100a", "preset": "exact", "running": "m1"}))
    with pytest.raises(SystemExit, match="its own OUT"):
        parity.resume(str(out), "sm_100a", "conservative", "B1")
    # and a rerun on another build would keep the old build's verdicts, so it is refused too
    current.unlink()
    with pytest.raises(SystemExit, match="its own OUT"):
        parity.resume(str(out), "sm_100a", "conservative", "B2")
    # a killed run on another build of a kernel OUT already holds is that build's kernel: refused, .current kept
    current.write_text(json.dumps({"id": "a", **here, "build": "B2", "running": "m1"}))
    with pytest.raises(SystemExit, match="its own OUT"):
        parity.resume(str(out), "sm_100a", "conservative", "B1")
    assert current.exists()
    current.unlink()
    assert parity.resume(str(out), "sm_100a", "conservative", "B1") == {"a"}


def test_a_build_is_a_committed_tree_its_library_and_its_engine(tmp_path):
    """A row's build is a commit whose tree git sees no change in and whose files every module runs from,
    the Rust library's sha256 and the hash of the loader's engine (its key and stamp), so an uncommitted edit
    is refused, and a rebuilt library, a re-mined table or another timing law is another build."""
    tree = tmp_path / "tree"
    tree.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                               "-c", "commit.gpgsign=false", *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q")
    (tree / "law.json").write_text("{}")
    (tree / ".gitignore").write_text("generated.py\nvenv/\n")
    tool = SimpleNamespace(__name__="tool", __file__=str(tree / "tool.py"))
    Path(tool.__file__).write_text("")
    git("add", "law.json", "tool.py", ".gitignore")
    git("commit", "-q", "-m", "tables")
    commit = parity.commit_of(str(tree), [tool])
    assert commit == git("rev-parse", "HEAD")
    # an edit to a tracked file, a new file, or a module the commit does not track is refused
    (tree / "law.json").write_text('{"a": 1}')
    with pytest.raises(SystemExit, match="committed build"):
        parity.commit_of(str(tree), [tool])
    git("checkout", "-q", "--", "law.json")
    (tree / "new.json").write_text("{}")
    with pytest.raises(SystemExit, match="committed build"):
        parity.commit_of(str(tree), [tool])
    # a new file is seen whatever status.showUntrackedFiles says
    git("config", "status.showUntrackedFiles", "no")
    with pytest.raises(SystemExit, match="committed build"):
        parity.commit_of(str(tree), [tool])
    (tree / "new.json").unlink()
    elsewhere = SimpleNamespace(__name__="elsewhere", __file__=str(tmp_path / "elsewhere.py"))
    with pytest.raises(SystemExit, match="does not track: elsewhere"):
        parity.commit_of(str(tree), [tool, elsewhere])
    # a loaded module git ignores in the tree is refused, and one outside the tree is not asked about
    generated = SimpleNamespace(__name__="generated", __file__=str(tree / "generated.py"))
    Path(generated.__file__).write_text("")
    with pytest.raises(SystemExit, match="does not track: generated"):
        parity.commit_of(str(tree), [tool], [generated, elsewhere])
    assert parity.commit_of(str(tree), [tool], [elsewhere]) == commit
    # a module in the venv is not asked about, though the venv lies in the tree; with the venv elsewhere, it is
    installed = SimpleNamespace(__name__="installed", __file__=str(tree / "venv" / "installed.py"))
    Path(installed.__file__).parent.mkdir()
    Path(installed.__file__).write_text("")
    assert parity.tree_state(str(tree), [tool], [installed], venv=str(tree / "venv")) == (commit, [])
    assert parity.tree_state(str(tree), [tool], [installed], venv=str(tmp_path / "venv"))[1] == [
        "modules its commit does not track: installed"]
    # an edit to a file git is told to assume unchanged or to skip
    for flag in ("--assume-unchanged", "--skip-worktree"):
        git("update-index", flag, "law.json")
        (tree / "law.json").write_text('{"a": 1}')
        with pytest.raises(SystemExit, match="assume unchanged or to skip: law.json"):
            parity.commit_of(str(tree), [tool])
        git("update-index", flag.replace("--", "--no-"), "law.json")
        git("checkout", "-q", "--", "law.json")
    # an OUT file inside the tree, which writing it would change, and a folder git does not know
    with pytest.raises(SystemExit, match="OUT files inside it"):
        parity.commit_of(str(tree), [tool], outside=[str(tree / "out.jsonl")])
    assert parity.commit_of(str(tree), [tool], outside=[str(tmp_path / "out.jsonl")]) == commit
    with pytest.raises(SystemExit, match="failed"):
        parity.commit_of(str(tmp_path / "missing"), [tool])
    # the library's bytes, and the engine's stamp or key, each make another build
    lib = tmp_path / "libsass_sched_ffi.so"
    lib.write_bytes(b"one build")
    lib_sha = parity.file_sha(str(lib))
    assert lib_sha == hashlib.sha256(b"one build").hexdigest()
    key = ("sm_100a", "conservative", "/bundle")
    stamp = ((("SASS_SCHED_KNOB", "1"),), (("/bundle/floors.json", 10, "d1"),))
    one = parity.build_id(commit, lib_sha, key, stamp)
    assert parity.BUILD.fullmatch(one) and one.startswith(f"{commit}/{lib_sha[:16]}/")
    assert parity.build_id(commit, lib_sha, key, (stamp[0], (("/bundle/floors.json", 10, "d2"),))) != one
    assert parity.build_id(commit, lib_sha, ("sm_100a", "hardware", "/bundle", ("law-inputs",)), stamp) != one
    assert parity.build_id(commit, hashlib.sha256(b"another build").hexdigest(), key, stamp) != one


def test_the_engine_is_the_loaders_record_of_the_scheduler_it_built():
    sched = object()
    engine = SimpleNamespace(sched=sched, stamp=("stamp",))
    loader = SimpleNamespace(key=lambda arch, mode: (arch, mode), ENGINES={("sm_100a", "conservative"): engine})
    assert parity.engine_of(loader, "sm_100a", "conservative", sched) == (("sm_100a", "conservative"), engine)
    with pytest.raises(SystemExit, match="keeps no engine"):
        parity.engine_of(loader, "sm_100a", "conservative", object())
    with pytest.raises(SystemExit, match="keeps no engine"):
        parity.engine_of(loader, "sm_100a", "exact", sched)


def fake_leg(tmp_path, monkeypatch, heads):
    """run()'s arguments for a two-kernel leg on fakes of the bridge, the loader and the worktree (whose commit is
    heads[-1] at each look, with leg.reasons as what git sees), and the state a test changes: the loader's engines,
    its law inputs, what each look at the tree was asked, and each library the bridge opened, with its bytes then.
    Opening a library rewrites the one --lib names, so only a hash of the private copy names what was opened."""
    import sched_rs_bridge as bridge
    lib = tmp_path / "libsass_sched_rs.so"
    lib.write_bytes(b"the library")
    sched = SimpleNamespace(reference_free=False)
    engine = SimpleNamespace(sched=sched, stamp=((), (("/bundle/floors.json", 10, "d1"),)))
    leg = SimpleNamespace(bridge=bridge, sched=sched, engine=engine, law="law 1", asked=[], opened=[], heads=heads,
                          reasons=[])
    leg.loader = SimpleNamespace(key=lambda arch, mode: (arch, leg.law), load=lambda arch, mode: sched,
                                 ENGINES={("sm_100a", "law 1"): engine})
    monkeypatch.setitem(sys.modules, "sass_sched", SimpleNamespace(loader=leg.loader))

    def use_library(path):
        leg.opened.append((path, Path(path).read_bytes()))
        lib.write_bytes(b"another library")
    monkeypatch.setattr(bridge, "use_library", use_library)

    def tree_state(tree, named, loaded=(), outside=()):
        leg.asked.append((list(named), list(loaded), outside))
        return heads[min(len(leg.asked), len(heads)) - 1], list(leg.reasons)
    monkeypatch.setattr(parity, "tree_state", tree_state)
    monkeypatch.setattr(parity, "draw", lambda *args: ([("k0", "a.cubin", "f0", 4), ("k1", "a.cubin", "f1", 4)], 2))
    for name, value in (("PYTHONHASHSEED", "0"), ("SASS_SCHED_DATA", str(tmp_path)), ("SASS_NATIVE_WALK", "1"),
                        ("VB_NATIVE_WALK", "1")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SASS_SCHED_REFERENCE_FREE", raising=False)
    leg.out = tmp_path / "out.jsonl"
    leg.args = SimpleNamespace(arch="sm_100a", preset="conservative", draw="2", out=str(leg.out),
                               corpus=str(tmp_path), lib=str(lib), bundle=str(tmp_path / "bundle"), max_rows=10 ** 9,
                               min_rows=0)
    return leg


def frozen_sys_path(monkeypatch):
    """sys.path less every folder in sass-isa (tools/stall, tools, tests and the unit's root, which conftest.py puts
    on it), as a tuple for the rest of the test, so an edit in place raises (even one "if X not in sys.path"
    guards, for X a folder in sass-isa) and a replacement left in place shows."""
    isa = Path(__file__).resolve().parents[2] / "sass-isa"
    kept = tuple(p for p in sys.path if not Path(os.path.realpath(p or ".")).is_relative_to(isa))
    monkeypatch.setattr(sys, "path", kept)
    return kept


@pytest.mark.parametrize("change, why", [("engine", "the bundle's files or the timing law changed"),
                                         ("law", "the bundle's files or the timing law changed"),
                                         ("commit", "the worktree changed"),
                                         ("edit", "the worktree changed")])
def test_run_writes_the_engines_build_and_stops_once_anything_changes(tmp_path, monkeypatch, change, why):
    """run() opens a private copy of the library and hashes it, runs Python's own walks, asks about the tree before
    the schedulers' code is imported and after the build, writes each kernel with the build of the loader's
    engine, and stops before writing a kernel measured after the engine, its key (the hardware law's inputs, so
    the loader's old record stays), the worktree's commit or what git sees in it changed. Each look at the tree
    is asked about every module loaded by then, one first imported during the leg included."""
    leg = fake_leg(tmp_path, monkeypatch, ["c" * 40])
    late = SimpleNamespace(__name__="late", __file__=str(tmp_path / "late.py"))

    def measure_kernel(measured_with, corpus, row, current):
        assert measured_with is leg.sched
        row["m1"] = {}
        if row["id"] == "k0":
            monkeypatch.setitem(sys.modules, "late", late)
        elif change == "engine":
            leg.loader.ENGINES[("sm_100a", "law 1")] = SimpleNamespace(sched=object(), stamp=())
        elif change == "law":
            leg.law = "law 2"
        elif change == "commit":
            leg.heads.append("d" * 40)
        else:
            leg.reasons.append("a tracked file was edited")
    monkeypatch.setattr(parity, "measure_kernel", measure_kernel)
    frozen = frozen_sys_path(monkeypatch)
    with pytest.raises(SystemExit, match=f"{why}.* during the leg, so k1 is not written"):
        parity.run(leg.args)
    assert sys.path is frozen
    build = parity.build_id("c" * 40, hashlib.sha256(b"the library").hexdigest(), ("sm_100a", "law 1"),
                            leg.engine.stamp)
    assert [(r["id"], r["build"]) for r in parity.out_rows(str(leg.out))] == [("k0", build)]
    # a private copy beside OUT, opened and then removed
    assert [(Path(path).parent, data) for path, data in leg.opened] == [(tmp_path, b"the library")]
    assert not Path(leg.opened[0][0]).exists()
    assert os.environ["SASS_NATIVE_WALK"] == os.environ["VB_NATIVE_WALK"] == "0"
    # the tree before the schedulers' code is imported, after the build, and before k0 is written
    assert [len(named) for named, _, _ in leg.asked][:3] == [2, 4, 4]
    assert leg.asked[1][0][1:3] == [leg.bridge, leg.loader]
    assert late not in leg.asked[1][1] and late in leg.asked[2][1]
    assert all(outside == [str(leg.out), str(leg.out) + ".current"] for _, _, outside in leg.asked)


def test_a_leg_nothing_changes_in_writes_every_kernel_and_leaves_sys_path_as_it_was(tmp_path, monkeypatch):
    """main() parses the leg's arguments and runs it to the end."""
    leg = fake_leg(tmp_path, monkeypatch, ["c" * 40])
    monkeypatch.setattr(parity, "measure_kernel", lambda measured_with, corpus, row, current: row.update(m1={}))
    a = leg.args
    frozen = frozen_sys_path(monkeypatch)
    parity.main([a.arch, a.preset, a.draw, a.out, "--corpus", a.corpus, "--lib", a.lib, "--bundle", a.bundle])
    assert sys.path is frozen
    assert [r["id"] for r in parity.out_rows(str(leg.out))] == ["k0", "k1"]


def test_run_refuses_a_commit_that_moves_while_the_scheduler_is_built(tmp_path, monkeypatch):
    leg = fake_leg(tmp_path, monkeypatch, ["a" * 40, "c" * 40])
    with pytest.raises(SystemExit, match=f"moved from {'a' * 40} to {'c' * 40}"):
        parity.run(leg.args)
    assert not leg.out.exists()


def test_measure_3_gives_each_check_the_words_of_the_schedule_it_judges(tmp_path, monkeypatch):
    """Python's check takes high words and Rust's 128-bit words: NVIDIA's in m1, Python's schedule in on_py,
    Rust's in on_rs."""
    los, his = [0x11, 0x22], [0x1, 0x2]
    inputs = SimpleNamespace(padding=0, his=his, los=los, words=[lo | hi << 64 for lo, hi in zip(los, his)],
                             texts=["NOP", "EXIT"], addrs=[0, 16], arch="sm_100a", preset="conservative", elf=None)
    py_his, rs_words = [0x5, 0x6], [0x33 | 0x7 << 64, 0x44 | 0x8 << 64]
    calls = []
    monkeypatch.setattr(parity, "read_inputs", lambda corpus, row: (inputs, None))
    monkeypatch.setattr(parity, "python_schedule", lambda sched, inp: ("accepted", py_his, {}))
    monkeypatch.setattr(parity, "rust_schedule", lambda inp: ("accepted", rs_words, {}))
    monkeypatch.setattr(parity, "python_check", lambda sched, inp, h: calls.append(("py", list(h))) or ([], None))
    monkeypatch.setattr(parity, "rust_check",
                        lambda inp, w: calls.append(("rs", list(w))) or ([], "AuthenticatedElf", None))
    row = {"id": "k"}
    parity.measure_kernel(None, "corpus", row, str(tmp_path / "out.jsonl.current"))
    assert calls == [("py", his), ("rs", inputs.words),
                     ("py", py_his), ("rs", [lo | hi << 64 for lo, hi in zip(los, py_his)]),
                     ("py", [0x7, 0x8]), ("rs", rs_words)]
    assert row["m2"]["py_status"] == row["m2"]["rs_status"] == "accepted" and set(row["m3"]) == {"on_py", "on_rs"}


# --- the summary -----------------------------------------------------------------------------------

def fields_part(rows, **verdicts):
    """One part of Measure 2's control fields as field_counts writes it: ``rows`` rows on which both sides agree
    in every field, with the fields in ``verdicts`` given instead."""
    part = {"rows": rows, "stall": {"eq": rows, "rs_lower": 0, "rs_higher": 0},
            "stall_sum": {"nv": 0, "py": 0, "rs": 0},
            "yield": {"eq": rows, "py1_rs0": 0, "py0_rs1": 0},
            "wbar": {"eq": rows, "py_only": 0, "rs_only": 0, "same_index": 0},
            "rbar": {"eq": rows, "py_only": 0, "rs_only": 0, "same_index": 0},
            "wait": {"eq": rows, "rs_lower": 0, "rs_higher": 0},
            "reuse": {"eq": rows, "py_only": 0, "rs_only": 0}}
    return {**part, **verdicts}


def stored_records(side, n, cls="raw"):
    """``n`` records of one side as compare keeps them (``as_row``), for a comparison whose counts have them."""
    return [[side, cls, 1, 5, "FixedRaw" if side == "rs" else cls, "R1", 1, 4, "verify"]] * n


def kernel_row(kid, preset="conservative", drop=(), **changes):
    """A kernel whose three measures are clean, with ``changes`` merged into its m1, m2, on_py or
    on_rs and the Measure 3 legs in ``drop`` left out."""
    def _clean_cmp(rs_n=0, py_n=0):
        return {"py_n": py_n, "rs_n": rs_n, "agreed": {"raw = FixedRaw": rs_n} if rs_n else {},
                "py_only": {}, "rs_only": {}, "spacing": {"eq": rs_n, "rs_lower": 0, "rs_higher": 0},
                "floor": {"eq": rs_n, "rs_lower": 0, "rs_higher": 0}, "loop_flag_differs": 0,
                "unpaired": {"py": {}, "rs": {}}, "disagreements": [], "key_disagreements": [],
                "unpaired_records": []}

    row = {"id": kid, "arch": "sm_100a", "preset": preset, "rows": 4, "padding": 1, "build": BUILD,
           "m1": {**_clean_cmp(rs_n=2, py_n=3), "rs_provenance": "AuthenticatedElf"},
           "m2": {"py_status": "accepted", "rs_status": "accepted", "rs_refused_opaque_only": False,
                  "noncontrol_changed": {"py": {"body": 0, "padding": 0}, "rs": {"body": 0, "padding": 0}},
                  "fields": {"body": fields_part(3, stall_sum={"nv": 11, "py": 12, "rs": 12}),
                             "padding": fields_part(1)}},
           "m3": {"on_py": _clean_cmp(), "on_rs": _clean_cmp()}}
    legs = {"m1": row["m1"], "m2": row["m2"], "on_py": row["m3"]["on_py"], "on_rs": row["m3"]["on_rs"]}
    for name, change in changes.items():
        legs[name].update(change)
    for name in drop:
        del row["m3"][name]
    return row


def test_the_summary_gate_on_hand_made_rows():
    clean = kernel_row("k0")
    gate, beside = parity.summarize([clean])[("sm_100a", "conservative")]
    assert set(gate) == set(parity.GATES) and parity.is_clean(gate)
    assert beside["m2 body stall rs_lower"] == 0
    assert (beside["m2 body stall sum py"], beside["m2 body stall sum rs"]) == (12, 12)
    # exact preset with rs_lower=1 is informational only; conservative with rs_lower=1 gates
    lower = {"body": fields_part(3, stall={"eq": 2, "rs_lower": 1, "rs_higher": 0},
                                 stall_sum={"nv": 11, "py": 12, "rs": 9}),
             "padding": fields_part(1)}
    exact_lower = kernel_row("k0_exact", preset="exact", m2={"py_status": "unverified", "fields": lower})
    assert parity.is_clean(parity.summarize([exact_lower])[("sm_100a", "exact")][0])
    cons_lower = kernel_row("k0_cons_lower", m2={"fields": lower})
    cons_gate, cons_beside = parity.summarize([cons_lower])[("sm_100a", "conservative")]
    assert {k: v for k, v in cons_gate.items() if v} == {"m2 conservative body stall rs_lower": 1}
    assert cons_beside["m2 body stall rs_lower"] == 1
    # Rust's static issue cycles above Python's on one kernel both accepted gate, whatever the preset
    higher = {"body": fields_part(3, stall={"eq": 2, "rs_lower": 0, "rs_higher": 1},
                                  stall_sum={"nv": 11, "py": 12, "rs": 13}),
              "padding": fields_part(1)}
    more_gate, more_beside = parity.summarize([kernel_row("k0_more", m2={"fields": higher, "words_equal": False})])[
        ("sm_100a", "conservative")]
    assert {k: v for k, v in more_gate.items() if v} == {parity.RS_MORE_CYCLES: 1}
    assert more_beside["m2 both accepted, words differ"] == 1
    assert parity.summarize([kernel_row("k0_more_refused", m2={"fields": higher, "rs_status": "refused"},
                                        drop=("on_rs",))])[("sm_100a", "conservative")][0][parity.RS_MORE_CYCLES] == 0
    # python crash meeting a rust refusal is NOT_COMPARED and tracked beside
    py_crash = kernel_row("k0_py_crash", m2={"py_status": "refused: RuntimeError", "py_detail": "RuntimeError: boom",
                                             "rs_status": "refused"}, drop=("on_py", "on_rs"))
    crash_gate, crash_beside = parity.summarize([py_crash])[("sm_100a", "conservative")]
    assert crash_gate[parity.NOT_COMPARED] == 1 and not parity.is_clean(crash_gate)
    assert crash_beside["python schedule errors"] == 1

    rows = [clean,
            kernel_row("k1", m2={"rs_status": "refused", "rs_refused_opaque_only": True}, drop=("on_rs",)),
            kernel_row("k2", m2={"rs_status": "refused"}, drop=("on_rs",)),
            kernel_row("k3", m1={"rs_provenance": "WordsOnly", "rs_n": 4, "rs_only": {"FixedRaw": 2},
                                 "disagreements": stored_records("rs", 2),
                                 "spacing": {"eq": 1, "rs_lower": 1, "rs_higher": 0}, "loop_flag_differs": 1,
                                 "key_disagreements": [["raw", 1, 5, "loop", False, True],
                                                       ["raw", 2, 6, "spacing", 3, 2]]}),
            kernel_row("k4", on_py={"rs_n": 3, "rs_only": {"FixedRaw": 3}, "disagreements": stored_records("rs", 3)}),
            # another engine's schedule is unverified: hazards both checks find on it gate nothing, nor does
            # Rust refusing it
            kernel_row("k5", preset="exact", m2={"py_status": "unverified", "rs_status": "refused"},
                       on_py={"py_n": 5, "rs_n": 5, "agreed": {"raw = FixedRaw": 5}}, drop=("on_rs",)),
            kernel_row("k6", m1={"rs_refusal": "RuntimeError: sass_rs_verify_words_v2 failed (rc -2): panic"}),
            {"id": "k7", "arch": "sm_100a", "preset": "conservative", "error": "killed during m2: over the cap"},
            kernel_row("k8", m2={"py_status": "refused: hazards",
                                 "noncontrol_changed": {"py": {"body": 0, "padding": 0},
                                                        "rs": {"body": 1, "padding": 0}}},
                       on_py={"rs_n": 4, "rs_only": {"FixedRaw": 4}, "disagreements": stored_records("rs", 4)},
                       on_rs={"py_n": 2, "py_only": {"raw": 2}, "disagreements": stored_records("py", 2)}),
            kernel_row("k9", preset="exact"),
            # the reference refused to check the kernel, so nothing was compared and it is no evidence
            kernel_row("k10", m1={"py_refusal": "GuessedRWError: guessed reads and writes"}),
            # Python's walk refused the whole kernel ("path"), which Rust's verify does not answer
            kernel_row("k11", m1={"unpaired": {"py": {"path": 1}, "rs": {}},
                                  "unpaired_records": stored_records("py", 1, cls=parity.UNPAIRED)}),
            # Python could not schedule at all, and Rust accepted
            kernel_row("k12", m2={"py_status": "refused: ContractUnavailable"}, drop=("on_py",)),
            # Rust accepted, and its words were never checked
            kernel_row("k13", drop=("on_rs",)),
            # Rust accepted with a changed row count, so it has no words to check, and Python had refused
            kernel_row("k14", m2={"py_status": "refused: ValueError", "rs_status": "accepted, row count changed"},
                       drop=("on_py", "on_rs")),
            # Rust's scheduler call failed
            kernel_row("k15", m2={"rs_status": "refused: RuntimeError", "rs_call_error": "RuntimeError: rc -2"},
                       drop=("on_rs",)),
            # an unverified schedule Python's own check finds clean is accepted, so Rust refusing it gates
            kernel_row("k16", preset="exact", m2={"py_status": "unverified", "rs_status": "refused"},
                       drop=("on_rs",)),
            kernel_row("k17", on_rs={"rs_n": 1, "unpaired": {"py": {}, "rs": {"ReuseCacheStaleWrite": 1}},
                                     "unpaired_records": stored_records("rs", 1, cls=parity.UNPAIRED)}),
            kernel_row("k18", on_py={"error": "TimeoutError: over the kernel's time"}),
            kernel_row("k19", on_rs={"py_n": 1, "rs_n": 1, "agreed": {"raw = FixedRaw": 1},
                                     "spacing": {"eq": 0, "rs_lower": 1, "rs_higher": 0},
                                     "floor": {"eq": 1, "rs_lower": 0, "rs_higher": 0},
                                     "key_disagreements": [["raw", 1, 5, "spacing", 3, 2]]}),
            # Rust accepted words the arch's edit suspension held back, and Python had refused
            kernel_row("k20", m2={"py_status": "refused: ValueError", "rs_status": "suspended"},
                       drop=("on_py", "on_rs")),
            # both sides schedule under another engine, and agree
            kernel_row("k21", preset="exact", m2={"py_status": "unverified"})]
    totals = parity.summarize(rows)
    gate, beside = totals[("sm_100a", "conservative")]
    assert {name: n for name, n in gate.items() if n} == {
        parity.NOT_COMPARED: 9,                          # k6, k7, k10, k12, k13, k14, k15, k18 and k20
        "rust call errors": 2,                           # k6 and k15
        "noncontrol changed, rust": 1,
        "m1 rust only": 2,
        "m1 spacing differs": 1,
        "m1 loop flag differs": 1,
        "m1 unpaired python": 1,
        "m1 rust provenance not AuthenticatedElf": 1,
        "m2 python accepted, rust refused (opaque branch only)": 1,
        "m2 python accepted, rust refused (other)": 2,   # k2 and k15
        "m2 rust accepted, python did not": 4,           # k8, k12, k14 and k20
        "m3 on python's words rust only": 7,             # k4 and k8
        "m3 on rust's words python only": 2,
        "m3 on rust's words spacing differs": 1,
        "m3 on rust's words unpaired rust": 1,
        "m3 rust hazards on accepted python schedules": 3,
        "m3 python hazards on accepted rust schedules": 3}  # k8 and k19
    assert beside["kernels"] == 18 and beside["kernel errors (parse, inputs, killed)"] == 1
    assert beside["m1 unpaired py path"] == 1 and beside["python check refusals"] == 1
    assert beside["on_py errors"] == 1
    exact = totals[("sm_100a", "exact")][0]
    assert {name: n for name, n in exact.items() if n} == {"m2 python accepted, rust refused (other)": 1}
    # each kernel alone: every one but k0, k5, k9 and k21 calls its arch and preset dirty, whichever gate it trips
    for row in rows:
        alone = parity.summarize([row])[(row["arch"], row["preset"])][0]
        assert parity.is_clean(alone) == (row["id"] in ("k0", "k5", "k9", "k21")), row["id"]
    # and is_clean reads every gate
    for name in parity.GATES:
        assert not parity.is_clean({**{g: 0 for g in parity.GATES}, name: 1}), name


def test_a_suspended_side_is_never_compared():
    """A side whose words an arch's edit suspension held back was never checked (Python's may even have
    had hazards), so its kernel is not fully compared, whichever side it is and whatever the other did.
    A suspended Rust is still an acceptance, never a refusal."""
    def gate_of(py, rs):
        return parity.summarize([kernel_row("k", m2={"py_status": py, "rs_status": rs})])[
            ("sm_100a", "conservative")][0]
    for py, rs in [("suspended", "refused"), ("suspended", "suspended"), ("accepted", "suspended"),
                   ("unverified", "suspended"), ("suspended", "accepted")]:
        gate = gate_of(py, rs)
        assert gate[parity.NOT_COMPARED] == 1 and not parity.is_clean(gate), (py, rs)
        assert gate["m2 python accepted, rust refused (other)"] == 0, (py, rs)
    assert gate_of("refused: ValueError", "suspended")["m2 rust accepted, python did not"] == 1
    # and Rust accepting what Python held back is that disagreement too
    assert gate_of("suspended", "accepted")["m2 rust accepted, python did not"] == 1


def test_mutual_refusal_prints_rust_refusal_note_and_tracks_py_barrier_cflow(tmp_path, capsys):
    """Mutual refusal (Python refused with hazards, Rust refused to schedule) passes every gate and is counted as a rust
    scheduling refusal, but a leg that compared no kernel's words never reads clean, while python_schedule/summarize
    track py_barrier_cflow."""
    row = kernel_row(
        "k_mut_refusal",
        drop=("on_rs",),
        m2={
            "py_status": "refused: hazards",
            "rs_status": "refused",
            "rs_refused_opaque_only": False,
            "py_barrier_cflow": "cflow_test_kind",
            "noncontrol_changed": {"py": {"body": 0, "padding": 0}},
            "fields": {},
        },
    )
    totals = parity.summarize([row])
    gate, beside = totals[("sm_100a", "conservative")]
    assert parity.is_clean(gate)
    assert beside[parity.RS_SCHED_REFUSED] == 1
    assert beside["m2 python barrier_cflow cflow_test_kind"] == 1

    out = tmp_path / "mutual.jsonl"
    out.write_text(json.dumps(row) + "\n")
    ok = parity.print_summary([str(out)])
    assert ok is False
    stdout = capsys.readouterr().out
    assert "sm_100a conservative: parity NOT clean (0 of 1 kernels fully compared, 1 rust scheduling refusals)" in stdout

    ks = SimpleNamespace(
        edit_refusal=None,
        hazards=[],
        barrier_hazards=[],
        infeasibilities=[],
        stats={"solver_rounds": 1},
        barrier_cflow="guard_cflow",
        packed_his=lambda his, allow_hazards=False: list(his),
    )
    sched = SimpleNamespace(mode="conservative", schedule_kernel=lambda *a, **kw: ks)
    inputs = SimpleNamespace(texts=["EXIT ;"], his=[0], addrs=None)
    py_status, py_his, py_counts = parity.python_schedule(sched, inputs)
    assert py_status == "accepted"
    assert py_his == [0]
    assert py_counts["py_barrier_cflow"] == "guard_cflow"


def test_the_summary_counts_the_kernel_a_killed_run_was_on(tmp_path, capsys):
    """A summary taken before the rerun that writes the killed row still counts that kernel, so parity is not
    clean on the kernels that happened to finish."""
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps(kernel_row("k0")) + "\n")
    parity.print_summary([str(out)])
    assert "sm_100a conservative: parity clean (1 of 1 kernels fully compared)" in capsys.readouterr().out
    (tmp_path / "out.jsonl.current").write_text(json.dumps({**kernel_row("k1"), "running": "m2"}))
    assert not parity.print_summary([str(out)])
    assert "sm_100a conservative: parity NOT clean (1 of 2 kernels fully compared)" in capsys.readouterr().out
    # the .current of a kernel OUT already holds is not counted twice
    (tmp_path / "out.jsonl.current").write_text(json.dumps({**kernel_row("k0"), "running": "m3"}))
    assert parity.print_summary([str(out)])
    assert "sm_100a conservative: parity clean (1 of 1 kernels fully compared)" in capsys.readouterr().out


def test_the_summary_refuses_a_missing_out_and_exits_1_when_not_clean(tmp_path, monkeypatch):
    """A leg that never wrote its OUT must not drop out of the summary unseen, and a script can take the
    verdict from the exit status."""
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps(kernel_row("k0")) + "\n")
    with pytest.raises(SystemExit, match="do not exist"):
        parity.print_summary([str(out), str(tmp_path / "typo.jsonl")])
    with pytest.raises(SystemExit, match="do not exist"):
        parity.print_summary([])
    # a leg that opened its OUT and measured nothing
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(SystemExit, match="hold no kernel"):
        parity.print_summary([str(out), str(tmp_path / "empty.jsonl")])
    # the kernel a killed run of another preset was on counts under its own preset, though OUT holds its id
    (tmp_path / "out.jsonl.current").write_text(json.dumps({**kernel_row("k0", preset="exact"), "running": "m2"}))
    assert not parity.print_summary([str(out)])
    (tmp_path / "out.jsonl.current").unlink()
    # one kernel twice (the same OUT given twice, or overlapping slices) is refused
    with pytest.raises(SystemExit, match="more than once"):
        parity.print_summary([str(out), str(out)])
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(kernel_row("k0")) + "\n")
    with pytest.raises(SystemExit, match="more than once"):
        parity.print_summary([str(out), str(other)])
    # another arch's own engine (its stamp names its own bundle files) is one build of that arch; a second engine
    # of one arch and preset, another library or commit even under another arch, a build not of build_id's form
    # (V12's "-dirty" ones), or a kernel with no build, is refused
    commit, library, engine = BUILD.split("/")
    other.write_text(json.dumps({**kernel_row("k5"), "arch": "sm_90a", "build": f"{commit}/{library}/{'f' * 16}"})
                     + "\n")
    assert parity.print_summary([str(out), str(other)])
    for arch, build in (("sm_100a", f"{commit}/{library}/{'f' * 16}"), ("sm_90a", f"{commit}/{'2' * 16}/{engine}"),
                        ("sm_90a", f"{'d' * 40}/{library}/{engine}"), ("sm_90a", f"{commit}-dirty/{library}/{engine}")):
        other.write_text(json.dumps({**kernel_row("k5"), "arch": arch, "build": build}) + "\n")
        with pytest.raises(SystemExit, match="one build"):
            parity.print_summary([str(out), str(other)])
    # alone, where no other build could refuse it
    other.write_text(json.dumps({**kernel_row("k5"), "build": f"{commit}-dirty/{library}/{engine}"}) + "\n")
    with pytest.raises(SystemExit, match="build_id's form"):
        parity.print_summary([str(other)])
    other.write_text(json.dumps({k: v for k, v in kernel_row("k5").items() if k != "build"}) + "\n")
    with pytest.raises(SystemExit, match="one build"):
        parity.print_summary([str(out), str(other)])
    # and so are OUT files whose rows all lack one (a V11 OUT alone)
    with pytest.raises(SystemExit, match="one build"):
        parity.print_summary([str(other)])
    frozen = frozen_sys_path(monkeypatch)
    with pytest.raises(SystemExit) as clean:
        parity.main(["summary", str(out)])
    out.write_text(json.dumps(kernel_row("k1", drop=("on_rs",))) + "\n")
    with pytest.raises(SystemExit) as dirty:
        parity.main(["summary", str(out)])
    # and as a script, through its __main__ block
    monkeypatch.setattr(sys, "argv", [parity.__file__, "summary", str(out)])
    with pytest.raises(SystemExit) as as_script:
        runpy.run_path(parity.__file__, run_name="__main__")
    assert (clean.value.code, dirty.value.code, as_script.value.code) == (0, 1, 1) and sys.path is frozen


def test_malformed_stored_rows_are_not_compared(tmp_path):
    """Malformed or empty stored legs fail closed as NOT_COMPARED instead of reading clean."""
    base = {"id": "k_bad", "arch": "sm_100a", "preset": "conservative", "build": BUILD}
    malformed_cases = [
        {**base, "m1": {}, "m2": {}, "m3": {}},
        {**base, "m1": kernel_row("x")["m1"], "m2": {"py_status": "accepted"}, "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": {"rs_status": "accepted"}, "m3": kernel_row("x")["m3"]},
        {**base, "m1": {}, "m2": kernel_row("x")["m2"], "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": kernel_row("x")["m2"], "m3": {"on_py": {}, "on_rs": {}}},
        {**base, "m1": {"py_n": 0, "rs_n": 0}, "m2": kernel_row("x")["m2"], "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": {"py_status": "accepted", "rs_status": "accepted"},
         "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": None, "m3": None},
        # count-only / truncated comparison dicts or non-dict subfields fail closed.
        {**base, "m1": kernel_row("x")["m1"], "m2": kernel_row("x")["m2"],
         "m3": {"on_py": {"py_n": 0, "rs_n": 0}, "on_rs": kernel_row("x")["m3"]["on_rs"]}},
        {**base, "m1": kernel_row("x")["m1"],
         "m2": {**kernel_row("x")["m2"], "rs_status": "refused", "noncontrol_changed": {}},
         "m3": {"on_py": kernel_row("x")["m3"]["on_py"]}},
        {**base, "m1": {**kernel_row("x")["m1"], "spacing": "bad"}, "m2": kernel_row("x")["m2"],
         "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"],
         "m2": {**kernel_row("x")["m2"], "fields": {"body": "bad"}}, "m3": kernel_row("x")["m3"]},
        # an accepted side's noncontrol counts with their parts missing would sum to zero changed rows
        {**base, "m1": kernel_row("x")["m1"],
         "m2": {**kernel_row("x")["m2"], "noncontrol_changed": {"py": {"body": 0, "padding": 0}, "rs": {}}},
         "m3": kernel_row("x")["m3"]},
        # a padding verdict that is no count, a missing padding part, a comparison without its agreed counts, and
        # one whose detail list is no list are not what compare_fields and compare write, so none reads clean
        {**base, "m1": kernel_row("x")["m1"],
         "m2": {**kernel_row("x")["m2"],
                "fields": {"body": fields_part(3), "padding": {**fields_part(1), "stall": "bad"}}},
         "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"],
         "m2": {**kernel_row("x")["m2"], "fields": {"body": fields_part(3)}}, "m3": kernel_row("x")["m3"]},
        {**base, "m1": {k: v for k, v in kernel_row("x")["m1"].items() if k != "agreed"},
         "m2": kernel_row("x")["m2"], "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": kernel_row("x")["m2"],
         "m3": {"on_py": kernel_row("x")["m3"]["on_py"],
                "on_rs": {**kernel_row("x")["m3"]["on_rs"], "disagreements": "bad"}}},
        # a map with a key compare never writes, a record that is not as_row's nine fields, an agreed
        # key with no record on either side, and a disagreement record with no count behind it
        {**base, "m1": {**kernel_row("x")["m1"], "unpaired": {"py": {}, "rs": {}, "extra": "bad"}},
         "m2": kernel_row("x")["m2"], "m3": kernel_row("x")["m3"]},
        {**base, "m1": {**kernel_row("x")["m1"], "disagreements": [[]]}, "m2": kernel_row("x")["m2"],
         "m3": kernel_row("x")["m3"]},
        {**base, "m1": kernel_row("x")["m1"], "m2": kernel_row("x")["m2"],
         "m3": {"on_py": {**kernel_row("x")["m3"]["on_py"], "agreed": {"x": 1}},
                "on_rs": kernel_row("x")["m3"]["on_rs"]}},
        {**base, "m1": kernel_row("x")["m1"], "m2": kernel_row("x")["m2"],
         "m3": {"on_py": kernel_row("x")["m3"]["on_py"],
                "on_rs": {**kernel_row("x")["m3"]["on_rs"], "disagreements": stored_records("rs", 1)}}},
    ]
    for idx, bad_row in enumerate(malformed_cases):
        gate, _ = parity.summarize([bad_row])[("sm_100a", "conservative")]
        assert gate[parity.NOT_COMPARED] == 1, f"case {idx}: {bad_row}"
        assert not parity.is_clean(gate), f"case {idx} must not be clean"
        out = tmp_path / f"bad_{idx}.jsonl"
        out.write_text(json.dumps(bad_row) + "\n")
        assert not parity.print_summary([str(out)])
        with pytest.raises(SystemExit) as rc:
            parity.main(["summary", str(out)])
        assert rc.value.code == 1

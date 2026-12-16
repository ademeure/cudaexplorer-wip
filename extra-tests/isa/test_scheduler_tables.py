"""The scheduler on the tables this checkout ships (scheduler/, sass-isa/timing, silicon_rules.json).

Each check here failed on an earlier package of the same tables: an exact-mode fill raised
AttributeError (ExactFloors.refreshed), the class-lowered floors ran without their base bound, a
guarded read raised KeyError (guard_silicon rows without writers), and every sm_120a contract
verdict said the timing law pins no contract table."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "scheduler"


def _bundle():
    from sass_sched import ArtifactBundle
    return ArtifactBundle(str(TABLES))


def _hi(**fields):
    from rsi_core import ctrl
    return ctrl.pack({"wbar": 7, "rbar": 7, **fields}, hi=True)


@pytest.fixture(scope="module")
def strict():
    from predict_stall import _load_pickle_cached
    return _load_pickle_cached(str(TABLES / "floors_strict_v22.pkl"))


def test_the_class_lowered_floors_keep_their_base_bound(strict):
    from predict_stall import ExactFloors, PairFloors, _load_pickle_cached
    full = _load_pickle_cached(str(TABLES / "floors_full_v28.pkl"))
    pair = PairFloors(full, strict)
    assert pair.base is not None and pair.figures is not None
    from floor_queries import pooled_key
    exact = ExactFloors(full, strict)
    # MOV.64 -> STG.E.ENL2.256 fell to 6 cycles at the eight positions that were measured there
    # and keeps its earlier 20 everywhere else.
    key = ("sm_120a", "MOV.64", "R", "STG.E.ENL2.256")
    assert key in exact.refreshed
    _a, psk, kind, csk = pooled_key("raw", key)
    lookup = ("sm_120a", psk, kind, csk, "MOV.64", "R", "STG.E.ENL2.256", 0)
    assert exact.raw_floor(*lookup, pos=("d0h0", "D1h0")) == 6
    assert exact.raw_floor(*lookup, pos=("d0h0", "D1h1")) == 20
    assert exact.raw_floor(*lookup, pos=None) == 20
    # The class-lowered chain holds the same read within its base tables' answer (the bound).
    read = ("sm_120a", psk, kind, csk, "MOV.64", "R", "STG.E.ENL2.256")
    assert pair.raw(*read, pos=("d0h0", "D1h0")) == 6
    assert pair.raw(*read) == 20
    # A class-lowered table without its base tables refuses instead of loading unbounded.
    for lopsided in (dict(strict, base=None), dict(strict, figures=None)):
        with pytest.raises(ValueError):
            PairFloors(full, lopsided)
        with pytest.raises(ValueError):
            ExactFloors(full, lopsided)
    # So does exact mode when the refreshed read lacks its earlier or its current row.
    def without_key(floors):
        return dict(floors, raw={k: v for k, v in floors["raw"].items() if k != key})
    no_earlier = dict(strict, base=dict(strict["base"], strict=dict(
        strict["base"]["strict"], floors=without_key(strict["base"]["strict"]["floors"]))))
    no_current = dict(strict, floors=without_key(strict["floors"]))
    for table in (no_earlier, no_current):
        with pytest.raises(ValueError):
            ExactFloors(full, table)
    # A refreshed read with no figures keeps its earlier floor at every position.
    figures = dict(strict["figures"], raw_pos={k: v for k, v in strict["figures"]["raw_pos"].items() if k != key})
    assert ExactFloors(full, dict(strict, figures=figures)).raw_floor(*lookup, pos=("d0h0", "D1h0")) == 20


def test_every_guard_silicon_row_names_its_writers():
    import silicon_rules
    import stall_laws
    rows = {(arch, key): row for arch, rec in silicon_rules.data()["branch_guard_war"].items()
            for key, row in (rec.get("guard_silicon") or {}).items()}
    assert sorted(rows) == [(a, k) for a in ("sm_100a", "sm_103a") for k in ("ISETP|R2UR", "ISETP|STS")]
    assert all(row.get("writers") and row.get("readers") for row in rows.values())
    assert stall_laws.guard_silicon_floor("sm_100a", "ISETP", "STS", "ISETP.GE.U32.AND", "STS") == 13
    assert stall_laws.guard_silicon_floor("sm_100a", "ISETP", "STS", "ISETP.GT.AND", "STS") is None
    # an accumulate class says whether it joins its pipe's pool (silicon_rules._war_writer_class)
    accumulate = []

    def walk(x):
        for k, v in x.items() if isinstance(x, dict) else ():
            if k == "accumulate":
                accumulate.append(v)
            walk(v)
    walk(silicon_rules.data()["branch_guard_war"])
    assert len(accumulate) == 62 and all(isinstance(a.get("joined"), bool) for a in accumulate)
    # the private source's answers for guard WARs that read accumulate classes
    for args, want in ((("sm_90a", "FADD", "ISETP.GE.U32.OR"), 3), (("sm_100a", "FADD", "ISETP.GE.U32.OR"), 1),
                       (("sm_100a", "IADD3", "LOP3.LUT.OR"), 2), (("sm_89", "FFMA", "PLOP3.LUT"), 8)):
        assert silicon_rules.branch_guard_war(*args, "safe", guard=True) == want, args


def test_the_law_digests_and_reads_match_the_shipped_law():
    import resolve
    import silicon_rules
    from lineinfo_split import latency
    digest = resolve.timing_digest()
    meta = silicon_rules.data()["law_class_floors_meta"]
    assert sorted(meta) == ["sm_100a", "sm_103a", "sm_120a"]
    assert {m["law_sha"] for m in meta.values()} == {digest}
    # sm_120a's DRAM busy line borrows the L2 line's points
    busy = resolve.load_busy("sm_120a", "LDG.E", "DRAM")
    assert (busy.get("value"), busy.get("status")) == (10, "inferred")
    # KernelScope's latency classes of the forms whose sm_100a pipe label the law corrects
    classes = {mn: latency.classify(mn + " R0, R1", "sm_100a")
               for mn in ("DMMA", "F2F.F64.F64", "FRND.F32.F64", "FRND.F64.F32")}
    assert classes == {"DMMA": "tensor", "F2F.F64.F64": "sfu", "FRND.F32.F64": "sfu", "FRND.F64.F32": "sfu"}


def test_the_timing_law_pins_the_sm_120a_contract_table():
    from kerneltools.sassedit import sched_audit
    got = sched_audit._contract_guard("sm_120a")
    assert not isinstance(got, dict), got


# The stalls the private source's scheduler gives the block below on the same tables.
SOURCE_STALLS = {"sm_100a": [2, 15, 1, 5], "sm_120a": [2, 13, 1, 5]}


@pytest.mark.parametrize("arch,mode", [("sm_100a", "nvidia_mimicry"), ("sm_100a", "exact"),
                                       ("sm_120a", "exact")])
def test_a_small_inline_block_schedules_through_the_shipped_tables(arch, mode):
    from sass_sched import Scheduler
    # A compiled S2R and EXIT around two inserted rows: an ISETP whose predicate guards an STS,
    # the guarded read the guard_silicon rows answer on sm_100a.
    texts = ["S2R R0, SR_TID.X", "ISETP.GE.U32.AND P0, PT, R0, 0x10, PT", "@P0 STS [R1], R0", "EXIT"]
    his = [_hi(stall=1, wbar=0), 0, 0, _hi(stall=5)]
    sched = Scheduler(arch, mode, _bundle(), python=True)
    result, tier, failures = sched.fill_ladder(texts, his, [16 * i for i in range(4)], free={1, 2})
    assert result is not None and result.ok, failures
    assert list(result.stalls) == SOURCE_STALLS[arch]


def test_an_internal_scheduler_error_says_so():
    from lineinfo_split.serve import inline_sass_errors
    payload = {"ok": False, "stage": "sched", "file": "k.cu", "line": 12, "error": (
        "workflow step 'apply-project' failed: k: scheduler-of-record (nvidia_mimicry) found no valid "
        "schedule for edited/inserted instruction(s) at [1, 2] (minimal-pin: fill_partial raised: "
        "KeyError('writers'))")}
    message = inline_sass_errors.describe(payload)["error"]
    assert "Internal error" in message and "KeyError('writers')" in message
    assert "Check the block" not in message
    # A refusal the scheduler raises on purpose is no internal error.
    refusal = dict(payload, error=payload["error"].replace("KeyError('writers')", "ValueError('wbar 6')"))
    assert "Internal error" not in inline_sass_errors.describe(refusal)["error"]
    # The engine's words may sit in the detail when an explanation leads the reply, and the
    # explanation of another tier's dependency does not hide the internal error.
    for detail in ({"error": payload["error"]}, {"raw_error": payload["error"]}):
        moved = dict(payload, error="Two rows are too close.", detail=detail, explain={
            "deps": [{"sentence": "R0 is read 2 cycles after it is written.", "consumer": {"line": 12}}],
            "fix": "Raise the stall."})
        assert "Internal error: the scheduler raised KeyError('writers')" in inline_sass_errors.describe(moved)["error"]

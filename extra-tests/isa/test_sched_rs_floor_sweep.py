"""tools/stall/sched_rs_floor_sweep.py's verdicts, on hand-made records of both sides.

Each case is one pair that an earlier sweep judged wrongly: a guard-law floor on the issue clock, a lower floor at a
shorter spacing, a record of Python's timed to a transfer, and a transfer record at another row or register.
"""
from types import SimpleNamespace

import sched_rs_floor_sweep as sweep
import sched_rs_parity as parity

#: rows 0 and 3 are the pair; rows 1 and 2 are transfers where Rust may file an open window
TEXTS = ["DMUL R2, R4, R6", "RET.REL.NODEC R20", "BSYNC B0", "DADD R8, R2, R2"]


def py(reg, spacing, floor, kind="raw", timed=True, cls="raw", family="verify"):
    return parity.Record("py", cls, 0, 3, kind, reg, spacing, floor, family, False, timed)


def rs(reg, spacing, floor, provenance="mined", consumer=3, cls="raw", kind="FixedRaw"):
    return parity.Record("rs", cls, 0, consumer, kind, reg, spacing, floor, provenance, False, True)


def rule(reg, cls):
    """A Rust record that refuses the rows by a rule, with no spacing or floor."""
    return parity.Record("rs", cls, 0, 3, "ScoreboardRaw", reg, None, None, "scoreboard.S3", False, False)


def verdicts(py_records, rs_records, transfers=None, cls="raw"):
    """The verdicts of Python's pairs (a transfer's own record is rs_only, which is not one of them)."""
    counts = sweep.compare(TEXTS, py_records, rs_records, transfers)["counts"][cls]
    return {what: n for what, n in counts.items() if n and what != "rs_only"}


def test_a_lower_guard_law_floor_is_lower_on_the_issue_clock():
    guard = py("R2", 2, 6, kind="guard", timed=False, family="guard")
    assert verdicts([guard], [rs("R2", 2, 3, provenance=sweep.GUARD_WALK)]) == {"rs_lower": 1}
    assert verdicts([guard], [rs("R2", 2, 6, provenance=sweep.GUARD_WALK)]) == {"eq": 1}
    # a stall-clock floor at least the guard floor holds it, because stalls never outnumber issue cycles
    assert verdicts([guard], [rs("R2", 2, 7)]) == {"eq": 1}


def test_a_lower_alloc_drain_floor_is_lower_on_the_issue_clock():
    drain = py("R2", 0, 20, kind="alloc-drain", timed=False, cls="alloc-drain", family="drain")
    rust = rs("R2", 0, 10, cls="alloc-drain", kind="TryAllocUndrained")
    assert verdicts([drain], [rust], cls="alloc-drain") == {"rs_lower": 1}
    assert verdicts([drain], [rust._replace(floor=20)], cls="alloc-drain") == {"eq": 1}


def test_a_register_rust_holds_only_by_a_rule_is_rs_rule_beside_one_it_floors():
    pair = [py("R2", 0, 6), py("R3", 0, 6)]
    assert verdicts(pair, [rs("R2", 0, 6, cls="law-raw"), rule("R3", "sb-raw")]) == {"rs_rule": 1, "cross": 1}
    assert verdicts(pair, [rs("R2", 0, 6), rule("R3", "raw")]) == {"rs_rule": 1}


def test_a_lower_floor_at_a_shorter_spacing_is_lower():
    assert verdicts([py("R2", 3, 7)], [rs("R2", 2, 6)]) == {"rs_lower": 1}
    assert verdicts([py("R2", 3, 7)], [rs("R2", 3, 7)]) == {"eq": 1}


def test_the_opaque_scan_records_last_hop_names_its_transfer():
    def spacing(route, consumer=3):
        return SimpleNamespace(route=route, consumer=consumer)
    assert sweep.transfer_row(spacing((None, (1, 3)))) == 1
    assert sweep.transfer_row(spacing((((None, (0, 2))), (2, 3)))) == 2
    # a branch's hop that lands before the consumer, a route given as rows, and no route name no transfer
    assert sweep.transfer_row(spacing((None, (1, 2)))) is None
    assert sweep.transfer_row(spacing(None)) is None


def test_a_record_timed_to_a_transfer_is_held_only_by_rusts_record_at_that_row():
    # the earlier-reader window Python's opaque scan times to the RET at row 1, beside the latest reader's own floor
    latest, opaque = py("R2", 0, 1, cls="war"), py("R2", 0, 8, cls="war")
    at_ret = rs("R2", 0, 8, provenance="opaque_ret", consumer=1, cls="war")
    at_bsync = rs("R2", 0, 8, provenance="opaque_bsync", consumer=2, cls="war")
    own = rs("R2", 0, 1, cls="war")
    via = {id(opaque): 1}
    assert verdicts([latest, opaque], [own, at_ret], via, "war") == {"eq": 1, "at_transfer": 1}
    assert verdicts([opaque], [at_ret], via, "war") == {"rs_opaque": 1, "at_transfer": 1}
    # Rust's window at another transfer, at a lower floor, or on another register holds nothing here
    assert verdicts([latest, opaque], [own, at_bsync], via, "war") == {"rs_lower": 1}
    assert verdicts([latest, opaque], [own, at_ret._replace(floor=6)], via, "war") == {"rs_lower": 1}
    assert verdicts([latest, opaque], [own, at_ret._replace(reg="R3")], via, "war") == {"rs_lower": 1}
    # nor at a longer spacing, where Rust may time a longer path to the transfer than Python
    assert verdicts([latest, opaque], [own, at_ret._replace(spacing=1, floor=9)], via, "war") == {"rs_lower": 1}
    # Python files a law window at the transfer as raw, Rust as law-raw
    law = py("R2", 0, 8)
    assert verdicts([law], [rs("R2", 0, 8, provenance="opaque_ret", consumer=1, cls="law-raw")],
                    {id(law): 1}) == {"rs_opaque": 1, "at_transfer": 1}
    # a record the walk did not time to a transfer is compared with Rust's record of the pair, as any other
    assert verdicts([latest, opaque], [own, at_ret], None, "war") == {"rs_lower": 1}

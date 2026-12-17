"""A hang capture whose record of every point is over the read-back budget keeps every warp with fewer points, the
mbarrier waits and barriers first, and names the points it left out. A warp that stopped storing then may be stuck or
spinning through a point left out, so only a warp proven to stand in a wait keeps a deadlock verdict.

On synthetic records and layouts, so no GPU or build is needed."""
from types import SimpleNamespace

from lineinfo_split.ktime import hang
from lineinfo_split.ktime.model import Point

ALL = 0xFFFFFFFF


class _Facts:
    exit_rows = (20,)

    def __init__(self):
        self.texts = {5: "BAR.SYNC.DEFER_BLOCKING 0x0", 8: "IADD3 R1, R2, R3, RZ",
                      12: "SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR6], R0", 13: "@!P0 BRA 0xc0",
                      15: "MOV R0, R1", 20: "EXIT", 25: "@P1 EXIT",
                      0: "LDC R1, c[0x0][0x37c]"}

    def origin(self, row):
        return hex(row * 16)


def _layout(facts=None):
    facts = facts or _Facts()
    pts = [Point(pid=0, kind="entry", row=0, pc="0x0"),
           Point(pid=2, kind="bar", row=5, pc="0x50"),
           Point(pid=3, kind="sb_wait", row=8, pc="0x80", loop_header=7),
           Point(pid=4, kind="mbar_wait", row=12, pc="0xc0", span=(12, 13)),
           Point(pid=5, kind="region", row=15, pc="0xf0")]
    pts += [Point(pid=1 if x == 20 else 6, kind="exit", row=x, pc=hex(16 * x)) for x in facts.exit_rows]
    return hang.plan_layout(pts, facts), facts


def _as_built(layout, facts):
    """``layout`` as the build leaves it when every stamp the plan asks for is placed, so the analysis may be
    certain about a record (with no such word, a wait whose post never fired is at or after the wait, not in it)."""
    for q in layout.points:
        sites, _notes = hang.point_sites(q, facts.texts, set())
        layout.stored[q.pid] = tuple(role for role, _row, _pos in sites)
        layout.lost[q.pid] = ()
    return layout


def _rec(layout, *, entry=1000, stamps=None, flags=hang.FLAG_ENTERED, warp=0):
    """A warp's record. ``stamps``: {pid: (pre, post) | (one,)}."""
    n = (layout.words_per_warp - layout.meta_words) // 2
    clocks = [0] * n
    clocks[hang.ENTRY_SLOT] = entry if flags else 0
    clocks[hang.GT_SLOT] = 5 << 32 if flags else 0
    for pid, vals in (stamps or {}).items():
        for s, v in zip(layout.slots[pid], vals):
            clocks[s] = entry + v if v is not None else 0
    return {"smid": 7 if flags else 0, "exit_id": 0, "flags": flags, "warp": warp,
            "launched": ALL if flags else 0, "left": [0 for _x in layout.exit_rows], "clocks": clocks}


def test_a_record_with_points_left_out_never_claims_a_deadlock_it_cannot_prove():
    """With a loop's points left out by the read-back budget, a spinning warp stores nothing, so its stopped
    record would read as a deadlock."""
    layout, facts = _layout()
    _as_built(layout, facts)
    layout.omitted = ("0x100",)
    # past the barrier (its post fired), then no stamp: stuck there, or spinning in the point left out
    past = _rec(layout, stamps={2: (300, 320)})
    an = hang.analyze([past], [[past], [dict(past)]], layout, facts)
    assert an["states"] == {"stuck": 1}
    assert an["verdict"] == "hang" and an["omitted"] == ["0x100"]
    head = hang.headline(an)
    assert head.startswith("HANG: 1 warp last at bar at 0x50"), head
    assert "1 point was not stamped (the read-back budget)" in head, head
    # a warp in a kept wait (its pre fired, its post did not) is proven there, points left out or not
    in_bar = _rec(layout, stamps={2: (300, None), 3: (100, 120)})
    assert hang.analyze([in_bar], [[in_bar], [dict(in_bar)]], layout, facts)["verdict"] == "deadlock"
    # but not inside a bracket or SASS block, whose loop may spin through points left out, nor at a wait whose
    # post is not placed everywhere, which the warp may be past
    held = hang.analysis._held_in_a_wait
    assert held({"waiting_in": {"kind": "bar"}}) and held({"waiting_in": {"kind": "mbar_wait"}})
    assert not held({"waiting_in": {"kind": "bar", "past_unknown": True}})
    assert not held({"waiting_in": {"kind": "bracket"}}) and not held({"waiting_in": {"kind": "sass_block"}})
    assert not held({})
    bracket = hang.plan_layout([Point(pid=0, kind="entry", row=0, pc="0x0"),
                                Point(pid=2, kind="bracket", row=5, pc="0x50", span=(5, 15)),
                                Point(pid=1, kind="exit", row=20, pc="0x140")], facts)
    _as_built(bracket, facts)
    bracket.omitted = ("0x80",)
    inside = _rec(bracket, stamps={2: (300, None)})
    an = hang.analyze([inside], [[inside], [dict(inside)]], bracket, facts)
    assert an["verdict"] == "hang", (an["verdict"], an["warps"][0])
    assert "may be stuck or spinning past the last stamp it took" in hang.headline(an)
    # POSITIVE CONTROL: with every point stamped, the same stopped record is a deadlock
    layout.omitted = ()
    an = hang.analyze([past], [[past], [dict(past)]], layout, facts)
    assert an["verdict"] == "deadlock" and "omitted" not in an


def test_the_fitter_keeps_the_waits_first_and_never_narrows_the_grid_for_a_point():
    P = SimpleNamespace
    _l, facts = _layout()
    pts = [P(kind="entry", pid=0, row=0), P(kind="region", pid=1, row=3),
           P(kind="sb_wait", pid=2, row=4), P(kind="mbar_wait", pid=3, row=5)]
    pts += [P(kind="exit", pid=10 + x, row=x) for x in facts.exit_rows]
    full = hang.plan_layout(pts, facts)
    small, left_out = hang.capture._fit_points(pts, facts, None, (), (), full.words_per_warp - 4)
    assert left_out and left_out[-1].kind == "region", left_out
    assert "mbar_wait" in {q.kind for q in small.points} and small.exit_slot, small
    # not even the entry and the EXITs fit
    assert hang.capture._fit_points(pts, facts, None, (), (), 2) is None

    # With three EXITs the fixed words pad to 20, and a region fits in that padding where a barrier does not:
    # the fitter skips the barrier and keeps the region
    class _Facts3(_Facts):
        exit_rows = (20, 25, 30)
    f3 = _Facts3()
    f3.texts[30] = "@P2 EXIT"
    pts3 = [P(kind="entry", pid=0, row=0), P(kind="bar", pid=1, row=5), P(kind="region", pid=2, row=15)]
    pts3 += [P(kind="exit", pid=10 + x, row=x) for x in f3.exit_rows]
    fixed_words = hang.plan_layout([q for q in pts3 if q.kind in ("entry", "exit")], f3).words_per_warp
    assert fixed_words == 20 and hang.plan_layout(pts3, f3).words_per_warp > 20
    small3, out3 = hang.capture._fit_points(pts3, f3, None, (), (), 20)
    assert [q.kind for q in small3.points] == ["region"] and [q.kind for q in out3] == ["bar"]
    assert len(small3.exit_slot) == 3 and small3.words_per_warp == 20


def test_a_point_the_request_named_ranks_before_every_wait():
    rank = hang.capture._keep_rank
    P = SimpleNamespace
    assert rank(P(kind="region", forced=True)) < rank(P(kind="mbar_wait")) < rank(P(kind="sb_wait"))
    assert rank(P(kind="bracket")) == rank(P(kind="region", pinned=True)) == -1

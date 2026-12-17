"""A Warp Timeline request that leaves the choice open: which requests the serve may pick for, and what it picks.
A request with no mode and no points stamps a kernel's mbarrier waits alone where it has any; one that names every
kind of point and no mode runs as Direct only where Detailed would time fewer than half of them and Direct more.
A count that fails picks nothing, so the request runs as it was asked."""
from types import SimpleNamespace
import pytest
from lineinfo_split.ktime.driver import modepick
from lineinfo_split.ktime.model import POINT_KINDS
from lineinfo_split.serve import ktime_ops, ktime_request as kreq

EVERY = {"points": {"kinds": list(POINT_KINDS)}}


def test_which_requests_leave_the_choice_open():
    assert kreq.stamps_are_open({}) and kreq.mode_is_open({})
    # marks and sections say where, not which points, so the points stay open
    assert kreq.stamps_are_open({"points": {"marks": True}})
    assert not kreq.stamps_are_open({"points": {"kinds": ["bar"]}}) and kreq.mode_is_open({"points": {"kinds": ["bar"]}})
    # a mode, or a choice only Detailed has, closes both
    for body in ({"capture_mode": "detailed"}, {"loops": "ring"}, {"quick": True}, {"max_shards": 2}):
        assert not kreq.mode_is_open(body) and not kreq.stamps_are_open(body), body
    assert kreq.mode_is_open({"loops": "last", "quick": False, "homes": "auto"})
    assert kreq.every_point(EVERY) and not kreq.every_point({"points": {"kinds": ["mbar_wait"]}})
    assert not kreq.every_point({}) and not kreq.every_point({"points": {"kinds": [1]}})


def test_open_points_stamp_the_mbarrier_waits_alone(monkeypatch):
    monkeypatch.setattr(modepick, "mbarrier_waits", lambda *a, **k: 0)
    assert modepick.mbarrier_instead(b"", "k") is None
    monkeypatch.setattr(modepick, "mbarrier_waits", lambda *a, **k: 14)
    note = modepick.mbarrier_instead(b"", "k")
    assert note["picked"] == "mbarrier" and note["asked"] == {} and note["words"] == modepick.MBARRIER_WORDS
    assert note["detail"].startswith("This kernel waits on mbarriers at 14 places.")


def test_every_point_runs_as_direct_only_where_detailed_times_few(monkeypatch):
    def counts(detailed, direct, points=100):
        monkeypatch.setattr(modepick, "points_timed", lambda cubin, fn, *, capture_mode, **_: (
            points, detailed if capture_mode == "detailed" else direct))
        return modepick.direct_instead(b"", "k", arch="sm_100a", max_shards=8)
    assert counts(detailed=50, direct=100) is None        # half or more: Detailed runs
    assert counts(detailed=30, direct=30) is None         # Direct times no more
    note = counts(detailed=30, direct=90)
    assert note["picked"] == "direct" and note["asked"] == {"capture_mode": "detailed"}
    assert note["detail"].startswith("Direct can time 90 of this kernel's 100 points in one build.")
    # a GPU that Direct does not build for makes no count at all
    monkeypatch.setattr(modepick, "points_timed", lambda *a, **k: 1 / 0)
    assert modepick.direct_instead(b"", "k", arch="sm_90a", max_shards=8) is None


def test_a_count_that_fails_picks_nothing(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("nvdisasm could not read it")
    monkeypatch.setattr(modepick, "mbarrier_instead", boom)
    monkeypatch.setattr(modepick, "direct_instead", boom)
    cap = SimpleNamespace(planning={"arch": "sm_90a", "capture_mode": None}, cubin=SimpleNamespace(dispatched=b""),
                          args=SimpleNamespace(symbol="k"))
    assert ktime_ops._pick(cap, {}) is None
    assert ktime_ops._pick(cap, EVERY) is None
    # but a request whose deadline passed during the count stops there
    def late(*a, **k):
        raise ktime_ops.budget_clock.BudgetExpired()
    monkeypatch.setattr(modepick, "mbarrier_instead", late)
    with pytest.raises(ktime_ops.budget_clock.BudgetExpired):
        ktime_ops._pick(cap, {})

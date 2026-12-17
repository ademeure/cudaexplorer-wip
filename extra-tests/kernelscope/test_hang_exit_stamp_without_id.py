"""In a hang capture, a warp whose exit stamp fired counts as timed even when its exit id is 0, as a guarded EXIT with
no free predicate leaves it; a warp with no fired exit stamp still counts as reaching no exit."""
from lineinfo_split import ktime_lens, ktime_sides


def _hang(exit_id, exit_fired):
    return {"capture_mode": "hang",
            "points": [{"id": 0, "kind": "entry", "slots": [0]}, {"id": 1, "kind": "exit", "slots": [1]}],
            "warps_total": 1,
            "warps": [{"exit_id": exit_id, "clocks": [0, 40 if exit_fired else 0], "fired": [True, exit_fired],
                       "rel_to_entry": True}]}


def test_fired_exit_stamp_without_id_is_timed():
    for exit_id in (0, 1):
        doc = _hang(exit_id, True)
        assert ktime_sides.warp_lives(doc) == [40]
        cov = ktime_lens.warp_coverage(doc)
        assert (cov["captured"], cov["pct"]) == (1, 100.0)
        assert "no_exit" not in cov


def test_warp_without_exit_stamp_reaches_no_exit():
    doc = _hang(0, False)
    assert ktime_sides.warp_lives(doc) == [None]
    cov = ktime_lens.warp_coverage(doc)
    assert (cov["captured"], cov["no_exit"]) == (0, 1)


def test_a_warp_with_no_fired_list_counts_by_its_exit_id_alone():
    """A clock is no proof of a stamp: an exit slot that never fired can hold anything, so without the fired list
    only the exit id counts."""
    for exit_id, counted in ((0, 0), (1, 1)):
        doc = _hang(exit_id, True)
        del doc["warps"][0]["fired"]
        assert ktime_lens.warp_coverage(doc)["captured"] == counted, exit_id


def test_a_malformed_exit_point_names_no_slot():
    for bad in (1, [-1], [True], "1"):
        doc = _hang(0, True)
        doc["points"][1]["slots"] = bad
        assert ktime_lens.warp_coverage(doc)["captured"] == 0, bad


def test_only_a_hang_capture_counts_the_exit_stamp_without_an_id():
    doc = dict(_hang(0, True), capture_mode="detailed")
    assert ktime_lens.warp_coverage(doc)["captured"] == 0

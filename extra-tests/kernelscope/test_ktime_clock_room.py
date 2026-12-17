"""Where one dispatch may bring back more than the read-back budget (32 MiB against the 8 MiB default behind Modal's web
front), a capture's clock buffers share what that ceiling holds past the outputs, so a record over the budget keeps
every warp instead of the first CTAs. A hang record is one buffer, as a direct capture's is, so it is planned under
the ceiling too, and one that is still too big keeps every warp with fewer points."""
from lineinfo_split import abi
from lineinfo_split.ktime import check, preflight, warning_codes

MiB = 1 << 20


def test_each_clock_buffer_takes_an_even_share_of_the_ceiling_past_the_outputs():
    assert preflight.clock_room(8 * MiB, 32 * MiB, 1) == 24 * MiB
    assert preflight.clock_room(8 * MiB, 32 * MiB, 2, 4 * MiB) == 12 * MiB
    # outputs read whole take their bytes first, so a larger record never turns their whole read into a cut one
    assert preflight.clock_room(8 * MiB, 32 * MiB, 1, 12 * MiB) == 20 * MiB
    # a share no larger than the budget is the budget, as without a ceiling
    assert preflight.clock_room(8 * MiB, 32 * MiB, 2, 20 * MiB) == 8 * MiB
    assert preflight.clock_room(8 * MiB, 8 * MiB, 1) == 8 * MiB


def test_a_hang_capture_that_names_no_budget_is_planned_under_the_ceiling(monkeypatch):
    monkeypatch.setattr(abi, "readback_ceiling_bytes", lambda: 32 * MiB)
    monkeypatch.setattr(abi, "readback_total_bytes", lambda: 8 * MiB)
    assert check.direct_budget("hang", None) == check.direct_budget("direct", None) == 32 * MiB
    # a budget the request names is its own, and a detailed capture spreads its clocks over the dispatch instead
    assert check.direct_budget("hang", 1 * MiB) == 1 * MiB
    assert [check.direct_budget(mode, None) for mode in ("detailed", "lifetime", None)] == [None] * 3
    # where the ceiling is the budget itself, the default holds
    monkeypatch.setattr(abi, "readback_ceiling_bytes", lambda: 8 * MiB)
    assert check.direct_budget("hang", None) is None


def test_a_hang_record_with_fewer_points_is_said_in_its_own_warning():
    note = ("a hang record of every point for each of the grid's 2368 warps is 17.6 MiB, over the 8 MiB read-back "
            "budget: every warp is recorded, with 210 of the 560 points (the named points, then the mbarrier waits "
            "and barriers first), so 350 points are not stamped. Fix: readback_bytes of at least 18451488 B stamps "
            "every point")
    assert warning_codes.code_warning(note).code == "hang_points_budget"

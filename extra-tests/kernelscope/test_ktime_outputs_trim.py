"""Before planning a capture, the serve cuts the kernel's read-back outputs where they leave the clock record no
room in the read-back budget. Outputs exactly at the budget leave a record that rides inline beside them nothing,
so they are cut; outputs beside a record that rides the worker's volume stay whole."""
from types import SimpleNamespace
from lineinfo_split.ktime import check
from lineinfo_split.serve import ktime_ops as ops

MiB = 1 << 20
# a direct capture on sm_100a of 4096 CTAs of 256 threads, with an 8 MiB budget, whose one f32 output fills it
PLANNING = {"arch": "sm_100a", "capture_mode": "direct", "grid": (4096, 1, 1), "block": (256, 1, 1),
            "readback_bytes": 8 * MiB}


def _spec():
    return [{"kind": "buffer", "elem": "f32", "count": 2_097_104, "read_back": 2_097_104}]


def _cap(spec):
    return SimpleNamespace(
        args=SimpleNamespace(args_spec=spec, meta=[{"name": "out", "role": "output"}]),
        opts=SimpleNamespace(capture_mode="direct", gpu_state=None, readback_bytes=8 * MiB),
        planning=PLANNING)


def test_outputs_exactly_at_the_budget_are_cut_for_an_inline_record():
    _err, count = check.preplan_refusal(_spec(), PLANNING)
    floor = count["record_max_bytes"]
    assert count["outputs_bytes_expected"] == count["budget_bytes"] == 8 * MiB and count["over"] is None
    # the least record still needs its room: together they are over, as the dispatch count says
    assert count["record_cliff"] is None and floor > 0
    assert check.budget_count(_spec(), arch="sm_100a", readback_bytes=8 * MiB,
                              clock_words=[floor // 4])["over"] == "dispatch"
    assert ops._outputs_over(count)
    # one byte under the budget less the record fits, at it it does not
    assert not ops._outputs_over(dict(count, outputs_bytes_expected=8 * MiB - floor))
    assert ops._outputs_over(dict(count, outputs_bytes_expected=8 * MiB - floor + 1))


def test_a_record_on_the_volume_leaves_outputs_that_fit_whole():
    _err, count = check.preplan_refusal(_spec(), PLANNING)
    volume = dict(count, record_cliff=count["record_max_bytes"] - 1)
    assert ops._inline_record_floor(volume) is None
    assert not ops._outputs_over(volume)
    assert ops._outputs_over(dict(volume, outputs_bytes_expected=8 * MiB + 1))


def test_the_run_cuts_the_outputs_and_says_how_they_are_compared():
    spec = _spec()
    refusal, count, cut = ops._readback_floor(_cap(spec), plan_only=True)
    assert refusal is None and cut is not None
    assert spec[0]["read_back"] < 2_097_104
    # after the cut the outputs and the least record fit together
    assert count["outputs_bytes_expected"] + count["record_max_bytes"] <= count["budget_bytes"]
    assert not ops._outputs_over(count)
    assert cut["words"].startswith("Kept the first ")
    assert "compared on the values kept and on its whole buffer's digest" in cut["words"]


def test_outputs_that_cannot_be_cut_are_left_to_the_plan_not_refused(monkeypatch):
    # nothing to cut (a packed member or a ktime_compare selection keeps its readback): outputs that
    # fit alone are no certain refusal, because the real record may ride the volume, so the plan decides
    monkeypatch.setattr(ops, "_outputs_cut", lambda cap, record_floor=None: None)
    refusal, count, cut = ops._readback_floor(_cap(_spec()), plan_only=True)
    assert cut is None and refusal is None
    assert ops._outputs_over(count) and not ops._outputs_over(count, with_record=False)


def test_a_record_over_the_budget_alone_keeps_its_own_refusal():
    # 262,144 CTAs: even the least record is over the 8 MiB, which no outputs cut helps
    planning = dict(PLANNING, grid=(262_144, 1, 1))
    spec = [{"kind": "buffer", "elem": "f32", "count": 262_144, "read_back": 262_144}]
    cap = _cap(spec)
    cap.planning = planning
    refusal, count, cut = ops._readback_floor(cap, plan_only=True)
    assert count["over"] == "record" and ops._inline_record_floor(count) is None
    assert cut is None and spec[0]["read_back"] == 262_144
    assert "fewer warps" in str(refusal) and refusal.detail.get("fit_ranges")

"""A KernelBox reschedule whose plan changed bytes but moved, renamed, folded and removed nothing, and whose model
predicts no fewer cycles, saves no new state: the reply says "applied": false and why (serve/kbox_resched.py
_nothing_gained), so nobody pays for a hardware verdict on a change predicted to be worth nothing."""
from lineinfo_split.serve import kbox_resched

PLAN = {"runs": 153, "regions": [], "reuse_before": 74, "reuse_after": 76,
        "predicted_cycles": {"before": 8358, "after": 8358}}
IDLE = {"n_moved": 0, "n_renamed": 0, "model_makespan": 5995, "static_stall_sum_before": 5995,
        "stall_cycle_delta": 0, "plan": PLAN}


def test_a_plan_that_moves_nothing_and_predicts_no_gain_says_why():
    assert kbox_resched._nothing_gained(IDLE) == (
        "it moved and renamed nothing, and its model predicts no gain (makespan 5995 → 5995); it would change "
        ".reuse flags 74 → 76, so it saved no new state. Force schedules again without the gain checks, which may "
        "reorder rows the model calls no faster")
    # a search region whose flags were stripped and added back holds as many .reuse flags as before
    same = dict(IDLE, plan=dict(PLAN, reuse_after=74, reuse_added=2))
    assert "it would move .reuse flags, as many as before, so it saved no new state" in kbox_resched._nothing_gained(same)
    # a whole-kernel plan always asks for the fill rung, so its fill tier is no repair
    assert kbox_resched._nothing_gained(dict(IDLE, sched={"tier": "fill"}))


def test_every_real_change_is_saved():
    for changed in ({"n_moved": 1}, {"n_renamed": 1}, {"model_makespan": 5990}, {"stall_cycle_delta": -3},
                    {"plan": dict(PLAN, predicted_cycles={"before": 8358, "after": 8300})},
                    {"plan": dict(PLAN, predicted_cycles={"before": 8358, "after": 8358,
                                                          "before_miss": 9000, "after_miss": 8900})},
                    {"plan": dict(PLAN, hoisted=2)}, {"plan": dict(PLAN, effort="obvious")},
                    {"plan": dict(PLAN, coalesced={"scalar_loads": 4, "vector_loads": 1, "widths": [128]})},
                    # a region the scheduler could not reorder: its identity refill may repair broken words, unpriced
                    {"plan": {"budget": 8}, "stall_cycle_delta": 6, "model_makespan": 6001},
                    # an explicit region whose unmoved order failed NVIDIA's words is filled, priced at a tie
                    {"plan": {"budget": 8, "predicted_cycles": {"before": 8358, "after": 8358}, "tied_order": True},
                     "sched": {"tier": "fill-rebar"}}):
        assert kbox_resched._nothing_gained(dict(IDLE, **changed)) is None, changed

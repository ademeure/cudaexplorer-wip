from __future__ import annotations
import pytest
from kernelbox.mcp.tools import run as run_tools


def _item(active="absent", **timings):
    t = dict(timings)
    if active != "absent":
        t["gpu_active_s"] = active
    return {"ok": True, "kind": "run_cubin_result@1", "timings": t}


def _split(results, *, total_s, queue_wait=0.0, kernel_time=True):
    """The envelope's split, checked to fit its call: no part below 0, the parts never more than
    total_s, and the benchmark's part never more than setup_s."""
    env: dict = {}
    run_tools._stamp_time_split(env, results, total_s=total_s, queue_wait=queue_wait,
                                kernel_time=kernel_time)
    parts = [env[k] for k in ("gpu_active_s", "modal_queue_s", "kbox_queue_s", "setup_s")
             if env[k] is not None]
    assert all(p >= 0 for p in parts) and sum(parts) <= env["total_s"] + 1e-9, env
    assert env["bench_overhead_s"] is None or 0 <= env["bench_overhead_s"] <= env["setup_s"]
    return env


def test_the_four_parts_add_up_to_the_whole_call():
    env = _split([_item(0.002), _item(0.003)], total_s=0.105, queue_wait=0.05)
    assert env["total_s"] == 0.105
    assert env["gpu_active_s"] == 0.005
    assert env["modal_queue_s"] == 0.0
    assert env["kbox_queue_s"] == 0.05
    assert env["setup_s"] == 0.05
    assert env["bench_overhead_s"] == 0.0
    assert "time_warning" not in env


@pytest.mark.parametrize("results, total_s, queue_wait, want", [

    ([_item(0.001)], 0.004, 1.5, {"kbox_queue_s": 0.004, "gpu_active_s": 0.0, "setup_s": 0.0}),

    ([_item(0.2)], 0.1, 0.0, {"gpu_active_s": 0.1, "setup_s": 0.0}),

    ([_item(0.3, modal_wait_s=5.0, modal_dispatch_id="d-1", modal_queue_s=4.0)], 1.0, 0.2,
     {"kbox_queue_s": 0.2, "gpu_active_s": 0.3, "modal_queue_s": 0.5, "setup_s": 0.0}),

    ([_item(0.001)], 0.0603, 0.06, {"gpu_active_s": 0.0003, "modal_queue_s": 0.0, "setup_s": 0.0}),
])
def test_no_part_is_larger_than_the_call(results, total_s, queue_wait, want):
    env = _split(results, total_s=total_s, queue_wait=queue_wait)
    assert {k: env[k] for k in want} == want
    assert not any(str(env[k]).startswith("-") for k in want)


@pytest.mark.parametrize("setup_s, warns", [(0.2499, False), (0.25, True), (0.4, True)])
def test_setup_warns_from_the_threshold(setup_s, warns):
    env = _split([_item(0.01)], total_s=0.01 + setup_s)
    assert ("time_warning" in env) is warns
    if warns:
        assert env["time_warning"].startswith(f"setup took {setup_s:.2f} s of this call's")
        assert env["time_warning"].endswith("GPU active 10 ms")
    assert run_tools.SETUP_WARN_S == 0.25


@pytest.mark.parametrize("bench, warns", [(0.3, False), (0.1501, False), (0.15, True)])
def test_the_asked_for_benchmarks_own_overhead_does_not_warn(bench, warns):
    """0.4 s of setup, ``bench`` of it in the benchmark and repeat phases the call asked for."""
    env = _split([_item(0.01, bench_overhead_s=bench / 2), _item(0.01, bench_overhead_s=bench / 2)],
                 total_s=0.42)
    assert env["setup_s"] == 0.4 and env["bench_overhead_s"] == round(bench, 4)
    assert ("time_warning" in env) is warns
    if warns:
        assert env["time_warning"] == (
            "setup took 0.40 s (0.25 s outside the asked-for benchmark and repeat) "
            "of this call's 0.42 s; GPU active 20 ms")


def test_the_benchmarks_part_is_never_more_than_setup_and_unknown_with_it():
    assert _split([_item(0.01, bench_overhead_s=0.5)], total_s=0.11)["bench_overhead_s"] == 0.1
    env = _split([_item(None, bench_overhead_s=0.5)], total_s=0.11)
    assert env["setup_s"] is None and env["bench_overhead_s"] is None


@pytest.mark.parametrize("modal, kbox, warns", [(0.6, 0.3999, False), (0.6, 0.4, True),
                                                 (0.0, 1.0, True)])
def test_the_two_queues_together_warn_from_the_threshold(modal, kbox, warns):
    results = [_item(0.01, modal_wait_s=2.0, modal_dispatch_id="d-1",
                     modal_queue_s=modal)]
    env = _split(results, total_s=0.02 + modal + kbox, queue_wait=kbox)
    assert ("time_warning" in env) is warns
    if warns:
        assert f"(Modal {modal:.2f} s, KernelBox {kbox:.2f} s)" in env["time_warning"]
        assert "setup took" not in env["time_warning"]
    assert run_tools.QUEUE_WARN_S == 1.0


def test_both_warnings_share_one_line():
    results = [_item(0.5, modal_wait_s=3.0, modal_dispatch_id="d-1", modal_queue_s=2.0)]
    env = _split(results, total_s=3.0)
    assert env["setup_s"] == 0.5
    assert env["time_warning"] == ("setup took 0.50 s and queues took 2.00 s (Modal 2.00 s, "
                                   "KernelBox 0.00 s) of this call's 3.00 s; GPU active 0.50 s")


def test_an_item_without_its_kernel_time_makes_the_call_unknown():
    """An older worker, a launch the worker could not time, a session on two GPUs: null, never
    too little."""
    for missing in ("absent", None):
        env = _split([_item(0.002), _item(missing)], total_s=1.0)
        assert env["gpu_active_s"] is None and env["setup_s"] is None
        assert "time_warning" not in env


def test_a_failed_item_adds_what_it_measured_or_nothing():
    failed = {"ok": False, "error": "RuntimeError: boom", "error_type": "RuntimeError",
              "timings": {"modal_wait_s": 1.0}}
    env = _split([_item(0.002), failed], total_s=0.1)
    assert env["gpu_active_s"] == 0.002
    assert _split([failed], total_s=0.1)["gpu_active_s"] is None


def test_a_tool_without_kernel_time_reports_null_but_still_warns_on_queues():
    env = _split([_item(0.002)], total_s=2.0, queue_wait=1.5, kernel_time=False)
    assert env["gpu_active_s"] is None and env["setup_s"] is None
    assert env["bench_overhead_s"] is None
    assert env["time_warning"].startswith("queues took 1.50 s (Modal 0.00 s, KernelBox 1.50 s)")
    assert env["time_warning"].endswith("GPU active unknown")


def test_modal_queue_is_summed_once_per_dispatch():
    """Every result of a dispatch carries its Modal split (one here lacks it); a yielding batch
    makes one dispatch per chunk."""
    first = _item(0.001, modal_wait_s=2.0, modal_dispatch_id="d-1", modal_queue_s=0.7)
    rest = _item(0.001, modal_wait_s=2.0, modal_dispatch_id="d-1")
    second = _item(0.001, modal_wait_s=1.0, modal_dispatch_id="d-2", modal_queue_s=0.2)
    env = _split([rest, first, rest, second], total_s=2.0)
    assert env["modal_queue_s"] == 0.9


def test_a_modal_result_without_its_dispatch_id_makes_the_modal_queue_unknown():
    env = _split([_item(0.001, modal_wait_s=2.0, modal_queue_s=0.7)], total_s=3.0)
    assert env["modal_queue_s"] is None and env["setup_s"] is None


@pytest.mark.parametrize("total_s, queue_wait, active, modal", [
    (0.105, 0.05, 0.002345, 0.0),
    (0.0003, 0.0001, 0.00015, 0.00006),
    (1.2345, 0.3333, 0.44445, 0.45555),
])
def test_the_rounded_parts_never_pass_the_rounded_total(total_s, queue_wait, active, modal):
    results = [_item(active, modal_wait_s=1.0, modal_dispatch_id="d-1", modal_queue_s=modal)]
    env = _split(results, total_s=total_s, queue_wait=queue_wait)
    assert round(env["kbox_queue_s"] + env["gpu_active_s"] + env["modal_queue_s"]
                 + env["setup_s"], 9) <= env["total_s"]


def test_a_modal_dispatch_without_its_split_makes_the_modal_queue_unknown():
    env = _split([_item(0.001, modal_wait_s=2.0, modal_dispatch_id="d-1")], total_s=2.0,
                 queue_wait=1.2)
    assert env["modal_queue_s"] is None and env["setup_s"] is None
    assert "(Modal unknown, KernelBox 1.20 s)" in env["time_warning"]


def test_a_one_item_result_carries_its_envelopes_split():
    env = _split([_item(0.01)], total_s=0.5)
    result: dict = {}
    run_tools.copy_time_split(env, result)
    assert result == {k: env[k] for k in run_tools.TIME_SPLIT_KEYS}
    assert result["time_warning"].startswith("setup took 0.49 s")

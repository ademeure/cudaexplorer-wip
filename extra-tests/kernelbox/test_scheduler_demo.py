"""Smoke + invariant tests for the scheduler demo, so the headline numbers it
prints stay honest."""
from __future__ import annotations

from kernelbox.priority_scheduler import ActorClass, SchedulerConfig, simulate
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts" / "research"))

from scheduler_demo import (
    build_flood_trace, build_trace, fifo_baseline, main, windowed_llm_share,
)


def test_build_trace_has_both_classes():
    tr = build_trace(seconds=30.0, n_humans=3, n_llms=4, slots=8, util=0.9, seed=1)
    assert any(a.actor is ActorClass.HUMAN for a in tr)
    assert any(a.actor is ActorClass.LLM for a in tr)


def test_priority_beats_fifo_on_human_latency():
    tr = build_trace(seconds=60.0, n_humans=4, n_llms=5, slots=8, util=0.92, seed=7)
    cfg = SchedulerConfig(total_slots=8, min_llm_share=0.25, min_llm_slots=1,
                          human_headroom=1)
    prio = simulate(tr, cfg)
    base = fifo_baseline(tr, 8)

    def p95(xs):
        return sorted(xs)[int(0.95 * len(xs))] if xs else 0.0

    # Humans get dramatically faster turnaround under priority.
    assert p95(prio.human_waits) < p95(base["human_waits"]) * 0.5
    # Nobody dropped.
    assert len(prio.completed) == len(tr)


def test_floor_protects_llm_under_human_flood():
    flood = build_flood_trace(seconds=40.0, slots=8, seed=2)
    floor = simulate(flood, SchedulerConfig(
        total_slots=8, min_llm_share=0.25, min_llm_slots=1, human_headroom=1))
    nofloor = simulate(flood, SchedulerConfig(
        total_slots=8, min_llm_share=0.0, min_llm_slots=0, human_headroom=0))
    wf = windowed_llm_share(floor, 40.0)
    nf = windowed_llm_share(nofloor, 40.0)
    assert nf < 0.10                      # without a floor, LLMs starve
    assert wf >= 0.20                     # the floor (X=0.25) holds
    assert wf > nf * 2                     # and it clearly helps


def test_main_runs_without_error(capsys):
    main(["--seconds", "20", "--seed", "3"])
    out = capsys.readouterr().out
    assert "priority scheduler" in out
    assert "floor" in out.lower()


def test_gantt_mode(capsys):
    main(["--gantt", "--seed", "5"])
    out = capsys.readouterr().out
    assert "Gantt" in out and "jumped ahead" in out
    assert "H" in out and "L" in out          # both classes rendered


def test_render_gantt_smoke():
    from scheduler_demo import render_gantt
    tr = build_trace(seconds=8.0, n_humans=1, n_llms=2, slots=2, util=0.9, seed=1)
    res = simulate(tr, SchedulerConfig(total_slots=2, min_llm_share=0.25,
                                       min_llm_slots=1))
    g = render_gantt(res)
    assert "time →" in g and len(g.splitlines()) > 1


def test_html_dashboard(tmp_path, capsys):
    out = tmp_path / "dash.html"
    main(["--seconds", "20", "--seed", "3", "--html", str(out)])
    page = out.read_text()
    assert "<!doctype html>" in page.lower()
    assert "faster" in page and "held" in page
    assert 'class="gantt"' in page          # the visual timeline rendered
    assert "<div class=\"run\"" in page     # at least one job bar


def test_gantt_html_pure():
    from scheduler_demo import _gantt_html, _gantt_demo
    res = _gantt_demo(2, 5, return_result=True)
    h = _gantt_html(res)
    assert "track" in h and "#3b82f6" in h and "#f59e0b" in h   # human + llm bars


def test_anim_data_shape():
    from scheduler_demo import anim_data
    tr = build_trace(seconds=15.0, n_humans=2, n_llms=2, slots=4, util=0.8, seed=4)
    res = simulate(tr, SchedulerConfig(total_slots=4, min_llm_share=0.25,
                                       min_llm_slots=1))
    d = anim_data(res, 4)
    assert d["slots"] == 4 and d["span"] > 0 and len(d["jobs"]) > 0
    j = d["jobs"][0]
    assert set(j) == {"id", "agent", "cls", "enq", "start", "fin", "slot"}
    assert j["cls"] in ("H", "L") and j["enq"] <= j["start"] <= j["fin"]
    # stable slot assignment: every slot in range, and no two time-overlapping
    # jobs share a slot (it's a valid interval coloring).
    js = d["jobs"]
    assert all(0 <= x["slot"] < 4 for x in js)
    for a in range(len(js)):
        for b in range(a + 1, len(js)):
            x, y = js[a], js[b]
            if x["slot"] == y["slot"]:
                assert not (x["start"] < y["fin"] and y["start"] < x["fin"]), (x, y)


def test_render_animated_html_structure():
    import json
    import re
    from scheduler_demo import render_animated_html
    tr = build_trace(seconds=12.0, n_humans=2, n_llms=2, slots=3, util=0.8, seed=2)
    res = simulate(tr, SchedulerConfig(total_slots=3, min_llm_share=0.25,
                                       min_llm_slots=1))
    h = render_animated_html(res, slots=3, title="Replay")
    assert "<!doctype html>" in h.lower()
    assert "requestAnimationFrame" in h and "DATA_JSON=" in h
    d = json.loads(re.search(r"DATA_JSON=(\{.*?\});", h).group(1))
    assert d["slots"] == 3 and len(d["jobs"]) > 0     # embedded data round-trips


def test_anim_cli_writes_file(tmp_path, capsys):
    out = tmp_path / "replay.html"
    main(["--anim", str(out), "--seed", "1"])
    page = out.read_text()
    assert "<!doctype html>" in page.lower() and "DATA_JSON=" in page
    assert "press play" in capsys.readouterr().out.lower()


def test_fifo_anim_jobs_valid_and_conflict_free():
    from scheduler_demo import fifo_anim_jobs
    tr = build_trace(seconds=15.0, n_humans=2, n_llms=3, slots=4, util=0.9, seed=3)
    js = fifo_anim_jobs(tr, 4)
    assert len(js) == len(tr)
    assert all(0 <= j["slot"] < 4 and j["enq"] <= j["start"] <= j["fin"] for j in js)
    for a in range(len(js)):
        for b in range(a + 1, len(js)):
            x, y = js[a], js[b]
            if x["slot"] == y["slot"]:
                assert not (x["start"] < y["fin"] and y["start"] < x["fin"])


def test_render_compare_html_structure():
    from scheduler_demo import render_compare_html
    h = render_compare_html([{"id": "p", "agent": "h0", "cls": "H", "enq": 0,
                              "start": 0, "fin": 1, "slot": 0}],
                            [{"id": "f", "agent": "h0", "cls": "H", "enq": 0,
                              "start": 2, "fin": 3, "slot": 0}],
                            slots=2, span=5.0, title="Cmp")
    assert "<!doctype html>" in h.lower()
    assert "DATA_A=" in h and "DATA_B=" in h and "requestAnimationFrame" in h
    assert "FIFO baseline" in h and "Priority scheduler" in h
    assert "humans waiting" in h


def test_anim_compare_cli_writes_file(tmp_path, capsys):
    out = tmp_path / "cmp.html"
    main(["--anim-compare", str(out), "--seed", "1"])
    page = out.read_text()
    assert "DATA_A=" in page and "DATA_B=" in page
    assert "pile up" in capsys.readouterr().out.lower()

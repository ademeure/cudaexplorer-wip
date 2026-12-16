from __future__ import annotations
import json
from types import SimpleNamespace
import pytest
from lineinfo_split.serve import mcp_binding, mcp_brief, mcp_pages
from lineinfo_split import ktime_lens


SMALL_CAP = mcp_binding.MIN_MAX_BYTES


_BENCH = {"median_ms": 1.5, "median_us": 1500.0, "min_ms": 1.4, "max_ms": 1.7,
          "mean_ms": 1.55, "mean_ci95_ms": 0.01, "iqr_ms": 0.1, "stddev_ms": 0.05,
          "cv": 0.03, "iters": 200, "samples_ms": [1.5 + i * 1e-4 for i in range(500)]}


def _h():
    return SimpleNamespace(server=SimpleNamespace(), _actor="human:local")


def test_a_tool_outside_the_set_and_a_refusal_are_untouched():
    """POSITIVE CONTROL for the scope: another tool's reply and a refusal
    keep their order and get no brief."""
    p = {"ok": True, "stage": "done", "rows": list(range(10)), "digest": "x"}
    assert mcp_brief.lead("bench_ledger", p) is p
    r = {"ok": False, "stage": "ktime", "code": "x", "error": "why", "summary": {}}
    assert mcp_brief.lead("ktime", r) is r
    out, _text_, _u = mcp_binding.shape_reply(_h(), "bench_ledger", p, SMALL_CAP)
    assert "brief" not in out and list(out) == list(p)


def test_human_intent_and_current_source_survive_brief_and_standard_replies():
    payload = {'ok': True, 'stage': 'done', 'run_id': 'rn_human',
               'benchmark': {'median_us': 4},
               'human_diff': '--- a/kernel.cu\n+++ b/kernel.cu\n@@ -1 +1 @@\n-old\n+intent\n',
               'sources': {'kernel.cu': 'intent\n'},
               'base_warning': 'Read the current source before editing.',
               'samples': [0] * 40000}
    for detail in ('brief', 'standard'):
        out = mcp_brief.at_detail('run', payload, detail,
                                 lambda value: len(json.dumps(value).encode()), lambda value: 'held')
        assert 'Read human_diff first' in out['brief']['human_edits']
        assert out['human_diff'] == payload['human_diff']
        assert out['sources'] == payload['sources']
        assert out['base_warning'] == payload['base_warning']


def test_a_brief_of_long_words_stays_whole_on_the_smallest_page():
    """Every string at its longest: the brief is cut to about 2 KB, so the
    8 KB first page still holds it whole ahead of the bulk."""
    long = "w" * 5000
    ev = {"waiter": {"text": long, "pc": "0x10"}, "producer": long, "median_cycles": 7,
          "share": 0.5}
    payload = {"ok": True, "stage": "ktime", "run_id": "rn_x",
               "summary": {"headline": long,
                           "key_metrics": {"kernel_cycles_median": 9,
                                           "kernel_cycles_note": "NOT directly comparable " + long,
                                           "coverage": {"captured": 1, "total": 2, "pct": 50.0,
                                                        "by": "x" * 120},
                                           "overhead": long},
                           "evidence": [ev] * 8, "caveats": [long] * 20},
               "ktime": {"points": [{"i": i, "pad": "p" * 300} for i in range(400)]}}
    b = mcp_brief.lead("ktime", payload)["brief"]
    assert len(mcp_binding._dumps(b).encode()) <= 2300, len(mcp_binding._dumps(b))
    out, text, _u = mcp_binding.shape_reply(_h(), "ktime", payload, SMALL_CAP)
    assert out["brief"] == b and len(text.encode()) <= SMALL_CAP
    assert text.startswith('{"ok":true,"stage":"ktime","brief":{"headline":"www')


def test_a_ktime_brief_says_which_outputs_were_not_checked():
    words = ("outputs not verified: every output the gate reads varies run to run, so none "
             "was checked against the base (param 5, 6, 7): ...")
    payload = {"ok": True, "stage": "ktime", "run_id": "rn_v",
               "summary": {"headline": "h", "key_metrics": {},
                           "caveats": ["some other note", words]}}
    line = "outputs NOT verified: every output varies run to run (param 5, 6, 7)"
    assert mcp_brief.lead("ktime", payload)["brief"]["outputs"] == line
    r = ktime_lens.with_lens_warning(payload)
    assert r["outputs_warning"] == line and "warning" not in r
    assert list(r)[:3] == ["ok", "stage", "outputs_warning"]

    out = mcp_brief.at_detail("ktime", r, "brief", mcp_binding._nbytes, hold=lambda v: "held")
    assert out["outputs_warning"] == line and out["brief"]["outputs"] == line
    assert "outputs_warning" not in str(out.get("omitted"))

    payload["summary"]["key_metrics"]["register_wall"] = {"text": "the register wall ..."}
    walled = ktime_lens.with_lens_warning(dict(payload, warning="own"))
    assert walled["warning"] == "the register wall ... Also: own"
    assert list(walled)[:4] == ["ok", "stage", "warning", "outputs_warning"]
    del payload["summary"]["key_metrics"]["register_wall"]
    payload["summary"]["caveats"] = ["output param 3 not checked: the base kernel's own two "
                                     "launches differ on them beyond ..."]
    assert mcp_brief.lead("ktime", payload)["brief"]["outputs"] == (
        "output param 3 not checked: it varies run to run")

    payload["summary"]["caveats"] = ["output param " + ", ".join(map(str, range(60)))
                                     + " not checked: the base kernel's own two launches ..."]
    assert mcp_brief.lead("ktime", payload)["brief"]["outputs"] == (
        "output param 0, 1, 2, 3, 4, 5, 6, 7 and 52 more not checked: they vary run to run")
    payload["summary"]["caveats"] = ["some other note"]
    assert "outputs" not in mcp_brief.lead("ktime", payload)["brief"]
    assert ktime_lens.with_lens_warning(payload) is payload


def test_the_run_brief_says_what_kernelbox_said_about_the_l2():
    note = "chained launches re-read the kernel's buffers from L2: this time is not a DRAM figure"
    between = "the L2 and the outputs the launch before it left"
    p = {"ok": True, "stage": "done", "run_id": "rn_l2",
         "timing": {"median_us": 11.13, "l2_note": note, "l2_between_launches": between}}
    b = mcp_brief.brief("run", p)
    assert (b["l2_note"], b["l2_between_launches"]) == (note, between), b
    long = "the written buffers pass half of this GPU's L2. " * 22
    cap = mcp_brief.NOTE_STR_MAX
    p["timing"] = {"median_us": 1.0, "l2_note": long}
    b = mcp_brief.brief("run", p)
    assert b["l2_note"] == long, b
    p["timing"] = {"median_us": 1.0, "l2_note": "y" * cap, "l2_between_launches": "z" * (cap + 1)}
    b = mcp_brief.brief("run", p)
    assert (b["l2_note"], b["l2_between_launches"]) == ("y" * cap, "z" * (cap - 1) + "…"), b
    p["timing"] = {"median_us": 1.0}
    b = mcp_brief.brief("run", p)
    assert "l2_note" not in b and "l2_between_launches" not in b, b


def test_the_run_brief_says_what_the_sanitizer_found():
    p = {"ok": True, "stage": "done", "run_id": "rn_z", "outcome": {"state": "ran", "n": 1},
         "sanitizer": {"status": "clean", "error_count": 0, "faults": []},
         "sanitizer_headline": "memcheck found no errors"}
    assert mcp_brief.brief("run", p)["sanitizer"] == "memcheck found no errors"
    p["sanitizer_headline"] = "Invalid __global__ read of size 4 at LDG.E R2, [R4] (k.cu:7)"
    assert mcp_brief.brief("run", p)["sanitizer"].startswith("Invalid __global__ read")

    del p["sanitizer_headline"]
    p["sanitizer"] = {"status": "errors", "error_count": 1, "faults": []}
    b = mcp_brief.brief("run", p)["sanitizer"]
    assert "errors" in b and "1 error" in b, b
    p["sanitizer"] = {"status": "no_output"}
    assert "no_output" in mcp_brief.brief("run", p)["sanitizer"]

    p["original"] = {"sanitizer": {"status": "errors", "faults": [{}]},
                     "sanitizer_headline": "Invalid __shared__ write at STS (k.cu:9)"}
    assert mcp_brief.brief("run", p)["sanitizer_original"].startswith("Invalid __shared__ write")

    p["original"] = {"sanitizer": {"status": "errors", "error_count": 2, "faults": []}}
    assert "2 error" in mcp_brief.brief("run", p)["sanitizer_original"]


def test_a_passing_run_brief_names_its_largest_difference():
    from lineinfo_split.serve import run_outcome
    y = {"name": "y", "role": "output", "identical": False, "max_abs_diff": 1e-6,
         "max_rel_diff": 1e-6, "read_back": 4}
    p = {"ok": True, "stage": "done", "run_id": "rn_w", "mode": "compare",
         "original": {"outputs": []}, "patched": {"outputs": []},
         "run": {"compare": [y, dict(y, name="ws", role="input", max_abs_diff=7.0)]},
         "verdict": {"pass": True, "input_checks": {"sets": [{"label": "seed 1", "pass": True, "compare": [
             dict(y, max_abs_diff=3e-3, max_rel_diff=2e-2)]}]}}}
    p["outcome"] = run_outcome.outcome(p)
    assert mcp_brief.brief("run", p)["worst_error"] == {
        "name": "y", "abs": 3e-3, "rel": 2e-2, "against": "original", "set": "seed 1", "ranked_by": "abs"}

    p["outcome"] = {"state": "fail", "worst": {"name": "y", "abs": 0.5}}
    assert "worst_error" not in mcp_brief.brief("run", p)
    p["outcome"] = {"state": "unverified", "worst_passing": {"name": "y", "abs": 0.5}}
    assert "worst_error" not in mcp_brief.brief("run", p)


def test_the_run_brief_says_patch_zero_ran_the_active_patch():
    from lineinfo_split.serve.run import _promotion_note
    note = _promotion_note("isass", 2, None)
    p = {"ok": True, "stage": "done", "patch_id": 2, "patch_note": note,
         "outcome": {"state": "ran"}}
    assert mcp_brief.brief("run", p)["patch_note"] == note

    assert "patch_note" not in mcp_brief.brief("run", dict(p, patch_note=None))


def test_the_run_brief_keeps_every_timing_qualifier():
    """(1) vs_previous dropped ``unchecked`` (a side whose outcome was
    'ran') and vs_original dropped ``inconclusive`` / ``within_quantum``;
    (12) ``cv`` had no unit."""
    p = {"ok": True, "stage": "done", "run_id": "rn_q",
         "outcome": {"state": "ran", "n": 1},
         "timing": {"time": "per_launch", "median_us": 4.0, "cv": 0.02, "iters": 100,
                    "compare": {"call": "PARITY", "delta_pct": 0.1, "noise_pct": 0.5,
                                "within_quantum": True, "inconclusive": "inside one step",
                                "rule": "kbox paired_verdict ...", "time": "per_launch"},
                    "prev": {"call": None, "delta_pct": -3.0, "median_us": 4.1,
                             "run_id": "rn_p", "launch_differs": ["grid"],
                             "unchecked": "a side had no expected output to check",
                             "why": "the previous run had another launch: grid",
                             "rule": "3 standard errors ...", "t": "2000-01-01"}}}
    b = mcp_brief.brief("run", p)
    vo, vp = b["vs_original"], b["vs_previous"]
    assert vo["within_quantum"] is True and vo["inconclusive"] == "inside one step", vo
    assert vp["unchecked"].startswith("a side had no") and vp["launch_differs"] == ["grid"], vp

    assert "rule" not in vo and "rule" not in vp and "t" not in vp, (vo, vp)
    assert b["cv_frac"] == 0.02 and "cv" not in b, b


def test_a_timed_compare_against_a_reference_is_named_vs_ref():
    p = {"ok": True, "stage": "done", "run_id": "rn_r", "outcome": {"state": "pass", "n": 1},
         "timing": {"median_us": 4.0, "compare": {"call": "FASTER", "delta_pct": -5.0}}}
    ref = {"version_id": "v_" + "a" * 24, "kind": "stated", "artifact": "k__ref", "label": "k__ref"}
    b = mcp_brief.brief("run", dict(p, reference=ref))
    assert b["vs_ref"]["call"] == "FASTER" and "vs_original" not in b, b
    assert b["reference"] == {"version_id": ref["version_id"], "kind": "stated"}, b
    b = mcp_brief.brief("run", p)
    assert b["vs_original"]["call"] == "FASTER" and "vs_ref" not in b and "reference" not in b, b


def test_an_uncatalogued_profile_offers_no_next_step_on_its_run_id():
    """(9) persisted: false: the run_id does not resolve, so the brief must
    not send the agent to profile_source with it."""
    p = {"ok": True, "stage": "done", "run_id": "rn_u", "persisted": False,
         "ncu": {"summary": {"duration_ns": 100.0}}}
    b = mcp_brief.brief("profile", p)
    assert "profile_source" not in b["next"] and "persisted: false" in b["next"], b

    b = mcp_brief.brief("profile", dict(p, persisted=True))
    assert b["next"].startswith("profile_source {name, run_id}"), b


def test_median_is_keeps_its_advice_whatever_the_note_says():
    """(12) the cut kept the start of the NOT-comparable note and lost its
    tail, the one line that says what to compare instead."""
    km = {"kernel_cycles_median": 9, "kernel_cycles_note": "NOT directly comparable " + "x" * 900,
          "previous_ktime": {"run_id": "rn_prev", "comparable": False,
                             "differs": ["grid", "gpu_type"], "unknown": ["inputs"]}}
    b = mcp_brief.brief("ktime", {"ok": True, "stage": "ktime", "run_id": "rn_x",
                                  "summary": {"key_metrics": km}})
    m = b["median_is"]
    assert m.endswith("compare the versions' run {bench: true} times"), m
    assert "rn_prev" in m and "grid" in m and "gpu_type" in m and len(m) <= 300, m


def test_the_trace_brief_names_records_in_flight():
    p = {"ok": True, "stage": "sass_trace", "run_id": "rn_t",
         "lost": {"records": 0, "of": 50, "pct": 0.0, "in_flight": 3, "why": "w"}}
    assert mcp_brief.brief("sass_trace", p)["lost"]["in_flight"] == 3


def _trace_page_payload():
    """A sass_trace_get reply whose records page (its own top-level ``page``:
    offset, count, total, next_offset, then the records) is the bulk."""
    recs = [{"pc": 16 * i, "op": "FFMA", "lanes": ["%08x" % (i * j) for j in range(32)]}
            for i in range(400)]
    return {"ok": True, "stage": "sass_trace", "run_id": "rn_t",
            "sasstrace": {"summary": {"headline": "400 records", "records": 2000,
                                      "warps_seen": 4}},
            "page": {"warp": 0, "offset": 0, "count": 400, "total": 2000,
                     "next_offset": 400, "records": recs}}


@pytest.mark.parametrize("tool", ["sass_trace_get", "probe"])
def test_an_outlined_reply_keeps_the_ops_own_page(tool):
    payload = _trace_page_payload()
    h = _h()
    for cap in (SMALL_CAP, mcp_binding.DEFAULT_MAX_BYTES):
        out, text, unheld = mcp_binding.shape_reply(h, tool, payload, cap)
        assert not unheld and len(text.encode()) <= cap and out["truncated"] is True
        assert out["page"]["handle"].startswith("pg_"), out["page"]
        op = out["op_page"]
        assert {k: op[k] for k in ("offset", "count", "total", "next_offset")} == \
            {"offset": 0, "count": 400, "total": 2000, "next_offset": 400}, op

        stub = op["records"]["$page"]
        code, part = mcp_binding._page_part(h, {"handle": out["page"]["handle"],
                                                "path": stub["path"], "limit": 1})
        assert stub["path"] == "/page/records" and code == 200, (stub, part)
        assert part["value"] == payload["page"]["records"][:1], part


def test_a_reply_without_its_own_page_gets_no_op_page():
    """POSITIVE CONTROL: only an op's own ``page`` moves."""
    payload = _trace_page_payload()
    payload["records"] = payload.pop("page")
    out, _t, _u = mcp_binding.shape_reply(_h(), "probe", payload, SMALL_CAP)
    assert "op_page" not in out and out["page"]["handle"].startswith("pg_")


@pytest.mark.parametrize("tool", ["run", "probe"])
def test_an_over_cap_reply_serializes_the_whole_once(tool, monkeypatch):
    payload = {"ok": True, "stage": "done", "outcome": {"state": "pass"},
               "timing": {"median_us": 3.0}, "run_id": "rn_r",
               "outputs": {"y": ["v" * 100] * 3000}, "bulk": ["b" * 100] * 3000}
    keys = set(mcp_brief.lead(tool, payload))
    whole, real = [], mcp_binding._dumps

    def counting(value):
        if isinstance(value, dict) and set(value) == keys:
            whole.append(1)
        return real(value)
    monkeypatch.setattr(mcp_pages, "_dumps", counting)
    out, text, unheld = mcp_binding.shape_reply(_h(), tool, payload,
                                                mcp_binding.DEFAULT_MAX_BYTES)
    assert not unheld and out["truncated"] is True and ("brief" in out) == (tool == "run")
    assert len(whole) == 1, len(whole)


@pytest.mark.parametrize("asked,ran,differs,display", [
    ("H100", "NVIDIA H200", True, "NVIDIA H200"),
    ("RTX-PRO-6000", "NVIDIA GeForce RTX 5070", True, "NVIDIA GeForce RTX 5070"),
    ("L4", "NVIDIA GeForce RTX 4090", True, "NVIDIA GeForce RTX 4090"),
    ("H100", "NVIDIA H100 80GB HBM3", False, "H100"),
    ("A100-40GB", "NVIDIA A100-SXM4-40GB", False, "NVIDIA A100-SXM4-40GB"),
    ("A100-40GB", "NVIDIA A100-SXM4-80GB", True, "NVIDIA A100-SXM4-80GB"),
    ("RTX-PRO-6000", "NVIDIA RTX PRO 6000 Blackwell Server Edition", False, "RTX-PRO-6000"),
    ("B200", "NVIDIA B200", False, "B200"),
    ("b300", "NVIDIA B300 SXM6 AC", False, "b300"),
    (None, "NVIDIA H200", False, "NVIDIA H200"),
])
@pytest.mark.parametrize("tool", ["run", "profile"])
def test_the_brief_names_the_device_and_a_substitute(tool, asked, ran, differs, display):
    gpu = {"device_name": ran, **({"gpu_type_requested": asked} if asked else {})}
    p = {"ok": True, "run_id": "rn_1", "execution": {"gpu": gpu}}
    b = mcp_brief.brief(tool, p)
    assert b["device"] == display and b["device_name"] == ran, b
    if differs:
        assert asked in b["device_note"] and ran in b["device_note"], b
    else:
        assert "device_note" not in b, b


def test_the_profile_brief_names_metrics_without_a_value():
    payload = {"ok": True, "stage": "done", "name": "art", "function": "k",
               "ncu": {"kernel_name": "k", "summary": {"duration_ns": 5.0},
                       "metrics": {"a.b": None},
                       "unknown_metrics": ["a.b"]},
               "run_id": "rn_q"}
    b = mcp_brief.brief("profile", payload)
    assert b["unknown_metrics"] == ["a.b"], b


def test_a_degraded_ktime_says_what_was_not_timed():
    """D7 NOT TIMED: a build that left points untimed says so in the brief:
    the points timed out of planned, and each region's pair and reason."""
    nt = [{"pc": "0x3f0", "kind": "sb_wait", "why": "an inserted row writes R8",
           "pair": {"rule": "S4", "kind": "war-nosb", "reg": "R82",
                    "producer": {"pc": "0x17c30"}, "consumer": {"pc": "0x17ed0"}}}]
    cov = {"points_planned": 40, "points_timed": 39, "percent": 97.5,
           "not_timed": nt, "rounds": 1, "rebuild_seconds": 120.0}

    doc = {"summary": {}, "instrumentation_plan": {"coverage": cov}}
    reply = {"ok": True, "stage": "ktime", "run_id": "rn_x", "ktime": doc,
             "summary": ktime_lens.lens_summary(doc)}
    b = mcp_brief.brief("ktime", reply)

    lean = mcp_brief.brief("ktime_get", {k: v for k, v in reply.items()
                                         if k != "ktime"})
    assert lean["not_timed"] == b["not_timed"]
    got = b["not_timed"]
    assert got["points_timed"] == 39 and got["points_planned"] == 40
    assert got["percent"] == 97.5 and got["rounds"] == 1
    assert got["regions"] == ["0x3f0 (S4 war-nosb R82 0x17c30->0x17ed0): "
                              "an inserted row writes R8"]

    b = mcp_brief.brief("ktime", {"ok": True, "stage": "ktime", "run_id": "rn_x"})
    assert "not_timed" not in b

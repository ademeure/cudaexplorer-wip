from __future__ import annotations
import json
from types import SimpleNamespace
from lineinfo_split.serve import mcp_binding, mcp_brief


def _h():
    return SimpleNamespace(server=SimpleNamespace(), _actor="human:local")


def _at(payload, level, tool="run", h=None):
    h = h or _h()
    return mcp_brief.at_detail(tool, payload, level, mcp_binding._nbytes,
                               hold=mcp_binding._holder(h, tool))


def _size(v):
    return mcp_binding._nbytes(v)


def test_a_job_never_seen_placed_has_no_placement_in_the_brief():
    """KernelBox's timeline has the job's end as submit_to_placed_s when its probe never saw it placed
    (a fast Modal run), so that number is no placement time."""
    ex = {"worker_s": 0.9, "batch": {"state": "finished",
                                     "timeline": {"placed": False, "submit_to_placed_s": 1.2, "total_s": 1.2}}}
    b = mcp_brief.brief("run", {"ok": True, "stage": "done", "execution": ex})
    assert b["worker_s"] == 0.9 and "placement_s" not in b and "queue_wait_s" not in b, b
    ex["batch"]["timeline"]["placed"] = True
    assert mcp_brief.brief("run", {"ok": True, "stage": "done", "execution": ex})["placement_s"] == 1.2


def test_a_plan_run_names_its_plan_in_the_brief():
    p = {"ok": True, "stage": "done", "run": {"plan": {"keys": ["grid"], "name": "k · f",
                                                        "hash8": "0123abcd"}},
         "run_id": "rn_1"}
    assert mcp_brief.brief("run", p)["plan"] == {"name": "k · f", "hash8": "0123abcd"}


def test_top_stalls_are_the_producers_numbers():
    p = {"ok": True, "stage": "done", "run_id": "rn_1",
         "profile_record": {"stalls": {"shares_pct": {"long_scoreboard": 12.34, "wait": 5.678}}}}
    assert mcp_brief.brief("profile", p)["top_stalls_pct"] == {"long_scoreboard": 12.34,
                                                                "wait": 5.678}


def test_a_big_reply_standard_does_not_cut_goes_whole_with_its_work_key():

    reply = {"ok": True, "stage": "done", "name": "k", "function": "f",
             "work_key": {"x": {"kind": "buffer", "elem": "f32", "count": 16}},
             **{f"fact_{i}": f"value {i:04d} " * 3 for i in range(150)}}
    assert _size(reply) > mcp_brief.STANDARD_WHOLE_MAX
    out = _at(reply, "standard")
    assert out["work_key"] == reply["work_key"] and "omitted" not in out


def test_the_ui_keys_alone_never_make_a_reply_cut():

    reply = {"ok": True, "stage": "done", "name": "k", "function": "f", "patched": "p1",
             "work_key": {f"x{i}": {"kind": "buffer", "elem": "f32", "count": 16} for i in range(200)}}
    assert _size(reply) > mcp_brief.STANDARD_WHOLE_MAX
    out = _at(reply, "standard")
    assert out["work_key"] == reply["work_key"] and "omitted" not in out


def test_a_refusal_or_failed_run_is_never_cut():
    for p in ({"ok": False, "stage": "request", "code": "bad_request", "error": "e",
               "detail": {"x": "y" * 2000}},
              {"ok": False, "stage": "done", "code": "launch_failed", "error": "e",
               "execution": {"bulk": "z" * 3000}}):
        for level in mcp_brief.DETAIL_LEVELS:
            assert _at(p, level) is p
            assert _at(p, level, tool="propose_version") is p


_BUILD = {
    "ok": True, "stage": "done", "source_from": {"artifact": "k", "why": "no source sent"},
    "name": "k", "version_id": "v_1", "arch": "sm_100a",
    "cubin_sha256": "ab" * 32, "timings_ms": {"nvcc": 1234.5},
    "kernels": [{"function": f"k{i}", "symbol": f"_Z2k{i}Pf", "registers": 128,
                 "shared_bytes": 4, "local_bytes": 0, "stack_bytes": 0,
                 "local_mem": {"kind": "arrays", "note": f"dynamic index in k{i}"},
                 "sass_rows": list(range(300))} for i in range(20)],
    "inline_sass": {"blocks": 2, "manifest": ["m" * 100] * 30},
    "inline_sass_patch": {"ok": True, "patch_id": 3, "cubin_sha256": "cd" * 32,
                          "verification": {"status": "verified"}},
    "nvcc_note": "--use_fast_math is on: nvcc_flags: [\"--no-fast-math\"] for IEEE math",
    "warnings": ["row 9: pin overridden"],
    "notes": ["unroll1: loop at 12 left untouched (parse error)", "register pressure is high",
              "restored 2 blocks", "spilling 40 bytes in the epilogue"],
    "version_row": {"desc": {"id": "v_1", "blob": "q" * 3000}},
}


def test_propose_version_standard_keeps_every_note_and_every_kernels_facts():
    out = _at(_BUILD, "standard", tool="propose_version")
    assert list(out)[:3] == ["ok", "stage", "source_from"], list(out)
    assert out["warnings"] == _BUILD["warnings"] and out["notes"] == _BUILD["notes"]

    assert len(out["kernels"]) == 20
    assert out["kernels"][19]["local_mem"]["note"] == "dynamic index in k19"
    assert "/kernels/0/sass_rows" in out["omitted"]["keys"]
    assert out["inline_sass_patch"] == _BUILD["inline_sass_patch"]
    assert out["inline_sass"]["blocks"] == 2 and out["nvcc_note"] == _BUILD["nvcc_note"]
    assert out["version_id"] == "v_1" and out["cubin_sha256"] == _BUILD["cubin_sha256"]
    assert "chars: get_page /version_row/desc/blob" in out["version_row"]["desc"]["blob"]


def test_unroll_diagnostics_are_news_not_bookkeeping():
    news, boring = mcp_brief.build_notes(_BUILD)
    assert "unroll1: loop at 12 left untouched (parse error)" in news and boring == 1


def test_a_build_that_patched_its_blocks_drops_the_patch_step_note():
    from lineinfo_split.serve.inline_sass_build import PATCH_NOTE_MARK
    step = ("inline SASS: 1 __sass__ block(s) rewritten to marker loops before the compile. "
            + PATCH_NOTE_MARK + ": inline_sass {name, expect} (POST /api/inline_sass)")
    patched = dict(_BUILD, notes=[step, "kept"], inline_sass_patch={"patch_id": "p1"})
    news, _ = mcp_brief.build_notes(patched)
    assert "kept" in news and not any(PATCH_NOTE_MARK in n for n in news)
    for unpatched in (dict(patched, inline_sass_patch={"ok": False, "code": "x"}),
                      dict(patched, inline_sass_patch=None)):
        assert step in mcp_brief.build_notes(unpatched)[0]


def test_propose_version_drops_the_patch_step_at_every_detail_level(monkeypatch):
    from lineinfo_split.serve import mcp_versions
    from lineinfo_split.serve.inline_sass_build import PATCH_NOTE_MARK
    step = "inline SASS: 1 __sass__ block(s) rewritten. " + PATCH_NOTE_MARK + ": inline_sass {name, expect}"
    p = {"ok": True, "name": "k", "notes": [step, "kept"], "inline_sass": {"blocks": 1},
         "cubin_sha256": "c" * 64, "inline_sass_store_sha256": "s" * 64, "working": "w1"}
    done = {"ok": True, "patch_id": "p1", "version_id": "v_2", "working": "w2", "base_sha256": "c" * 64,
            "manifest_sha256": "s" * 64}
    monkeypatch.setattr(mcp_versions, "_patch_this_build", lambda *a, **k: done)
    out = mcp_versions._reapply_inline_sass(None, {}, "k", p)
    assert out["inline_sass_patch"]["patch_id"] == "p1", out
    assert out["notes"] == ["kept"], out["notes"]
    for detail in ("standard", "full"):
        shaped = mcp_brief.at_detail("propose_version", out, detail, mcp_binding._nbytes)
        assert not any(PATCH_NOTE_MARK in str(n) for n in shaped.get("notes") or []), (detail, shaped)


def test_propose_version_brief_is_todays_brief_with_warnings_and_hint():
    b = _at(dict(_BUILD, storage_warning="saving is behind", hint="h"), "brief",
            tool="propose_version")
    assert b["brief"] is True and b["storage_warning"] == "saving is behind" and b["hint"] == "h"


def test_a_ktime_reply_keeps_its_lens_and_names_its_document():
    """ktime's answer is its lens (summary) and point table: kept whole at
    "standard"; the captured document is named in omitted."""
    p = {"ok": True, "stage": "ktime", "run_id": "rn_k",
         "summary": {"headline": "the median warp waits on LDG", "caveats": [
             "2 warps never reached EXIT"], "key_metrics": {"kernel_cycles_median": 5965,
                                                           "table": list(range(400))}},
         "points": [{"pc": i} for i in range(100)],
         "ktime": {"warps": [{"w": i} for i in range(400)],
                   "notes": ["the ring wrapped: 3% of records lost"]}}
    out = _at(p, "standard", tool="ktime")
    assert out["summary"] == p["summary"] and out["points"] == p["points"], list(out)
    assert out["brief"]["caveats"] == 1
    assert out["ktime"]["warps"][-1]["$more"] == 400 - mcp_brief.LIST_MAX, out["ktime"]

    assert out["ktime"]["notes"] == p["ktime"]["notes"]


def test_take_detail_reads_max_bytes_0_as_full_and_brief_as_its_old_spelling():
    td = mcp_binding._take_detail
    assert td("run", {}) == ("standard", None)
    assert td("run", {}, whole=True) == ("full", None)
    assert td("run", {"detail": "brief"}, whole=True) == ("brief", None)
    assert td("propose_version", {"brief": True}) == ("brief", None)
    assert td("propose_version", {"brief": False}) == ("full", None)

    args = {"detail": "brief"}
    assert td("status", args) == (None, None) and args == {}
    level, refusal = td("status", {"detail": "x"})
    assert level is None and refusal[0] == 400 and refusal[1]["code"] == "bad_detail", refusal


def test_a_bulk_zone_keeps_its_skeleton_a_trace_s_overrun_guard_first():
    p = {"ok": True, "stage": "sass_trace", "run_id": "rn_t",
         "summary": {"headline": "1024 records"},
         "sasstrace": {"guard": {"overrun": True, "buffer": "y", "past_end_bytes": 64},
                       "warnings": ["the kernel wrote 64 bytes past y"],
                       "fence_note": "tracing fences can hide races",
                       "rows": [{"idx": i, "pc": hex(i * 16), "sass": "FFMA R1, R2, R3, R4"}
                                for i in range(500)],
                       "records": list(range(4000))}}
    out = _at(p, "standard", tool="sass_trace")
    st = out["sasstrace"]
    assert st["guard"] == p["sasstrace"]["guard"] and st["warnings"] == p["sasstrace"]["warnings"]
    assert st["fence_note"] == p["sasstrace"]["fence_note"]
    assert len(st["rows"]) == mcp_brief.LIST_MAX + 1 and st["rows"][-1]["$more"] == 492
    assert out["omitted"]["keys"]["/sasstrace/records"] == mcp_binding._nbytes(list(range(4000)))


def test_a_profiles_stall_coverage_stays():
    p = {"ok": True, "stage": "done", "run_id": "rn_p",
         "profile_record": {"stalls": {"shares_pct": {"wait": 60.0, "long_scoreboard": 40.0},
                                       "coverage": "partial", "missing": ["stall_tex"]},
                            "per_insn": [{"pc": i, "stall": 1.0} for i in range(300)],
                            "raw": list(range(900))}}
    out = _at(p, "standard", tool="profile")
    st = out["profile_record"]["stalls"]
    assert st["coverage"] == "partial" and st["missing"] == ["stall_tex"]


def test_omitted_sizes_are_the_wire_bytes():
    big = [2 ** 63 + i for i in range(20)]
    p = {"ok": True, "stage": "done", "run_id": "rn_1", "outputs": [{"name": "y",
         "role": "output", "values": big}], "pad": ["x" * 290] * 30}
    out = _at(p, "standard")
    from rsi_core import exact_ints
    want = mcp_binding._nbytes(exact_ints.stringify(big)[0])
    assert out["omitted"]["keys"]["/outputs/0/values"] == want > mcp_binding._nbytes(big)


def test_a_textedit_checks_row_table_is_bulk_and_its_dump_text_whole():
    rows = [{"idx": i, "addr": 16 * i, "origin": hex(16 * i), "text": f"FFMA R{i}, R2, R5, 1;",
             "yours": {"S": 1}, "scheduler": {"S": 1}, "verdict": "ok", "why": []}
            for i in range(120)]
    p = {"ok": True, "verdict": "ok", "stage": "done", "op": "check", "changed": 0,
         "reordered_rows": 9, "check": {"ok": True, "rows": rows, "summary": {"ok": 120}}}
    out = _at(p, "standard", tool="sass_textedit")
    assert out["verdict"] == "ok" and out["reordered_rows"] == 9, out
    assert out["check"]["rows"][-1] == {"$more": 112, "path": "/check/rows", "offset": 8}, out
    assert out["omitted"]["handle"] and out["check"]["summary"] == {"ok": 120}
    assert _size(out) < _size(p) // 4, (_size(out), _size(p))

    fix = "raw DMMA.8x8x4 R4 -> [7] DADD on R4: spacing 4 < floor 8 " + "w" * 380 + " fix: make [7] wait 8"
    p.update(as_written="refuse", fix=fix)
    p["check"]["gate"] = {"verdict": "ok", "fix": fix}
    out = _at(p, "standard", tool="sass_textedit")
    assert out["fix"] == fix and out["check"]["gate"]["fix"] == fix, out
    dump = {"ok": True, "stage": "done", "op": "dump", "text": "x" * 20000}
    assert _at(dump, "standard", tool="sass_textedit") is dump


def test_a_list_of_long_strings_is_capped_never_dropped():
    p = {"ok": True, "stage": "done", "run_id": "rn_1",
         "execution": {"log_lines": ["L%d " % i + "w" * 400 for i in range(20)]},
         "pad": ["x" * 290] * 30}
    out = _at(p, "standard")
    lines = out["execution"]["log_lines"]
    assert len(lines) == mcp_brief.LIST_MAX + 1 and lines[-1]["$more"] == 12, lines[-1]
    assert lines[0].startswith("L0 ") and "chars: get_page /execution/log_lines/0" in lines[0]


def test_a_wide_table_surfaces_its_qualifiers_before_it_is_left_out():
    table = {f"pc{i}": {"stall": 1.0} for i in range(100)}
    table["pc7"] = {"stall": 2.0, "warning": "sampled 3 of 40 warps", "coverage": "partial",
                    "warnings": ["replayed twice", "counter overflow"]}
    p = {"ok": True, "stage": "done", "run_id": "rn_p", "profile_record": {"per_pc": table},
         "pad": ["x" * 290] * 30}
    out = _at(p, "standard", tool="profile")
    assert "/profile_record/per_pc" in out["omitted"]["keys"]
    assert out["nested_notes"]["/profile_record/per_pc/pc7/warning"] == "sampled 3 of 40 warps"
    assert out["nested_notes"]["/profile_record/per_pc/pc7/coverage"] == "partial"

    assert out["nested_notes"]["/profile_record/per_pc/pc7/warnings/1"] == "counter overflow"


def _sweep_reply(n=16, cut=24, scored=False):
    """A sweep reply in the shape serve/sweep_ops.py answers since the run's
    own verdict reads each point: per-state counts, the failed or slowest
    point as the aggregate's `worst`, and `score` only for a population
    that passed whole (else null, with `score_why`)."""
    rows = [{"point": i, "dims": {"N": 1024 * (i + 1)}, "state": "pass",
             "time_us": 10.0 + i, "ref_time_us": 11.0 + i, "speedup": 1.1,
             "cubin_sha256": "ab" * 32, "launch": {"grid": [i + 1, 1, 1], "block": [128, 1, 1]}}
            for i in range(n)]
    agg = {"state": "pass", "points": n + cut, "pass": n + cut, "fail": 0,
           "refused": 0, "error": 0, "unverified": 0,
           "worst": {"point": 7, "time_us": 17.0},
           "score": {"geomean_speedup": 1.1, "timed_points": n + cut,
                     "worst": {"point": 5, "speedup": 1.02}}}
    if not scored:
        rows[3].update(state="refused", why="dispatch_too_large: 3.1 GB over the 2 GB item cap")
        rows[4].update(state="unverified", why="unverified: the run's outcome is 'ran'")
        agg.update(state="fail", **{"pass": n + cut - 2, "refused": 1, "unverified": 1},
                   worst={"point": 3, "state": "refused"}, score=None,
                   score_why=["1 point(s) failed, refused or errored",
                              "1 point(s) unverified"])
    return {"ok": True, "stage": "done", "sweep_id": "sw_0123456789abcdef", "name": "k",
            "function": "f", "cubin_sha256": "ab" * 32, "dispatches": 2,
            "dispatch_errors": ["RuntimeError: the transport broke"],
            "store_note": None,
            "aggregate": agg, "compare": {"ref": "original"}, "rows": rows,
            "rows_total": n + cut, "rows_cut": cut,
            "next": 'sweep_get {name: "k", sweep_id: "sw_0123456789abcdef", offset: 16}'}


def test_a_sweep_brief_with_no_score_says_why_whole():
    """No score: the brief says score null and every reason, never a
    speedup; the counts are per state; no worst point outside a score."""
    b = mcp_brief.brief("sweep", _sweep_reply())
    assert "score" in b and b["score"] is None, b
    assert b["score_why"] == _sweep_reply()["aggregate"]["score_why"], b
    assert "geomean_speedup" not in json.dumps(b), b
    assert b["counts"] == {"pass": 38, "fail": 0, "refused": 1, "error": 0,
                           "unverified": 1}, b
    assert b["verdict"] == "fail" and b["points"] == 40, b
    assert "worst" not in b, b
    assert b["rows_cut"] == 24 and b["sweep_id"] == "sw_0123456789abcdef"
    assert b["next"].startswith("sweep_get") and b["dispatch_errors"] == 1, b
    assert mcp_brief.brief("sweep_get", _sweep_reply())["verdict"] == "fail"


def test_a_scored_sweep_brief_carries_its_score_and_its_worst():
    b = mcp_brief.brief("sweep", _sweep_reply(scored=True))
    assert b["score"] == {"geomean_speedup": 1.1, "timed_points": 40,
                          "worst": {"point": 5, "speedup": 1.02}}, b
    assert b["worst"] == {"point": 5, "speedup": 1.02}, b
    assert "score_why" not in b, b
    b = mcp_brief.brief("sweep", dict(_sweep_reply(scored=True),
                                      store_note="the record could not be written"))
    assert b["store_note"].startswith("the record"), b


def test_a_sweep_s_rows_ride_standard_whole():
    """The rows are what the sweep was asked for, already cut by its limit:
    the standard level keeps all 16, with each refused row's why."""

    p = dict(_sweep_reply(), plan_evaluated=[{"i": i, "text": "y" * 150} for i in range(40)])
    out = _at(p, "standard", tool="sweep")
    assert out["plan_evaluated"][-1].get("$more"), "the fixture must be trimmed"
    assert out["rows"] == p["rows"]
    assert out["rows"][3]["why"].startswith("dispatch_too_large")


def test_a_sweep_brief_says_where_its_rows_are():
    """task 002 (tail stream): sweep_get at detail "brief" hid the rows, and the
    agent found them only through get_page path /rows."""
    p = _sweep_reply()
    for tool in ("sweep", "sweep_get"):
        out = _at(p, "brief", tool=tool)
        words = out["brief"]["rows_get"]
        assert words.startswith(f"{len(p['rows'])} rows are this reply's rows"), words
        assert 'path: "/rows"' in words and "omitted.handle" in words, words

        assert "rows" in out["omitted"]["keys"] and out["omitted"]["handle"]

    assert "rows_get" not in mcp_brief.brief("sweep", {k: v for k, v in p.items() if k != "rows"})


def test_sweep_is_in_the_core_profile():
    assert {"sweep", "sweep_get"} <= set(mcp_binding.DEFAULT_MENU)


def test_a_ktime_brief_names_the_defines_that_ran():
    """ktime's reply carries the active define set at its top level (step 3,
    via the subject block): the brief surfaces it."""
    p = {"ok": True, "stage": "ktime", "run_id": "rn_k",
         "summary": {"headline": "the median warp waits on LDG",
                     "key_metrics": {"kernel_cycles_median": 5965}},
         "defines": ["DOUBLE_BUFFER"], "defines_from": "launch_spec"}
    b = mcp_brief.brief("ktime", p)
    assert b["defines"] == ["DOUBLE_BUFFER"] and b["defines_from"] == "launch_spec"
    assert _at(p, "standard", tool="ktime")["brief"]["defines"] == ["DOUBLE_BUFFER"]
    q = {k: v for k, v in p.items() if k not in ("defines", "defines_from")}
    assert "defines" not in mcp_brief.brief("ktime", q)


def test_a_profile_brief_names_the_defines_that_ran():
    """profile's reply carries the active define set at its top level (step 3):
    the brief surfaces it."""
    p = {"ok": True, "stage": "done", "run_id": "rn_p",
         "profile_record": {"stalls": {"shares_pct": {"wait": 60.0}}},
         "defines": ["USE_TMA", "WARP_SPECIALIZE"], "defines_from": "launch_spec"}
    b = mcp_brief.brief("profile", p)
    assert b["defines"] == ["USE_TMA", "WARP_SPECIALIZE"]
    assert b["defines_from"] == "launch_spec"
    assert _at(p, "standard", tool="profile")["brief"]["defines"] == \
        ["USE_TMA", "WARP_SPECIALIZE"]
    q = {k: v for k, v in p.items() if k not in ("defines", "defines_from")}
    assert "defines" not in mcp_brief.brief("profile", q)

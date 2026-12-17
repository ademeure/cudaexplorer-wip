"""The decision numbers of a GPU verb's /mcp reply, first.

For run, ktime, profile, sass_trace, sweep (and their *_get forms) and bench_pair
the binding answers ``ok``, ``stage``, then ``brief`` (verdict, key times,
coverage, losses, run id and a ``next`` step, all picked from the reply, never
recomputed), then the lead keys (``lost``, ``same_as``, ``digest*``,
``compare*``, ``match*``), then the rest. An over-cap outline keeps ``brief`` and
the lead keys whole (up to ``PIN_MAX`` each). A refusal is untouched. /mcp only.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Optional

from rsi_core import exact_ints

# shown first after ``brief``: a wrapped trace's loss, output digests and compares, and the build a measurement made
# first (mcp_build_first.py)
_LEAD_RE = re.compile(r"^(digest|compare|match)")
_LEAD_FIXED = ("lost", "same_as", "human_diff", "sources", "base_warning", "built_first")
_REFUSAL_LEAD = ("ok", "stage", "verdict", "code", "error", "hint")
# a bigger lead key is still placed first but outlined like any other member
PIN_MAX = 2048
# brief strings are cut here, so the brief stays near 2 KB and fits an 8 KB page
_STR_MAX = 300
_WAIT_MAX = 200
_UNMEASURED_MAX = 900
_ROLE_MAX = 600
_WARNING_MAX = 600


def _at(doc, *path):
    for k in path:
        if isinstance(doc, dict):
            doc = doc.get(k)
        elif isinstance(doc, list) and isinstance(k, int) and -len(doc) <= k < len(doc):
            doc = doc[k]
        else:
            return None
    return doc


def _cut(s, n: int = _STR_MAX) -> Optional[str]:
    if not isinstance(s, str) or not s:
        return None
    return s if len(s) <= n else s[:n - 1] + "…"


def _pick(d, keys) -> Optional[dict]:
    if not isinstance(d, dict):
        return None
    out = {k: (_cut(d[k]) if isinstance(d[k], str) else d[k])
           for k in keys if d.get(k) is not None}
    return out or None


# Left out of a verdict's brief: the rule's prose, a ledger timestamp and an
# ABBA compare's per-round and per-side bulk (side_times carries the numbers).
# Every qualifier stays; other values over _VERDICT_VALUE_MAX are left to the reply.
_VERDICT_DROP = ("rule", "t", "order", "round_delta_pct", "order_note", "sides", "items",
                 # a Compare's clock and thermal checks: their caveats are the brief's own lines
                 "clocks", "thermal", "clock_caveat", "thermal_caveat")
_VERDICT_VALUE_MAX = 200


def _verdict(d) -> Optional[dict]:
    """A timing verdict with every qualifier the op returned, strings cut."""
    if not isinstance(d, dict):
        return None
    import json as _json
    small = [k for k in d if k not in _VERDICT_DROP and k != "call"
             and (not isinstance(d[k], (dict, list))
                  or len(_json.dumps(d[k], default=str)) <= _VERDICT_VALUE_MAX)]
    return _pick(d, ["call"] + small)


def _tokens(s: str) -> set:
    return {t for t in re.split(r"[^A-Z0-9]+", s.upper()) if t}


def _device(p: dict) -> dict:
    """The result's display name and its routing label, plus the recorded board."""
    from kerneltools.gpu_catalog import result_gpu_name
    g = (_at(p, "execution", "gpu") or p.get("gpu")
         or _at(p, "ktime", "run_provenance", "gpu")
         or _at(p, "sasstrace", "run_provenance", "gpu"))
    g = g if isinstance(g, dict) else {}
    name = g.get("device_name")
    if not isinstance(name, str) or not name.strip():
        return {}
    asked = g.get("gpu_type_requested") or _at(p, "run", "gpu_type") or p.get("gpu_type")
    out = {"device": _cut(result_gpu_name(asked, name)), "device_name": _cut(name)}
    if asked:
        out["gpu_type"] = asked
    if isinstance(asked, str) and _tokens(asked) and not _tokens(asked) <= _tokens(name):
        out["device_note"] = _cut(f"asked for {asked} but ran on {name}, so these numbers "
                                  f"are the {name}'s")
    return out


def _gpu_facts(p: dict) -> dict:
    """The board uuid (8 hex), ``worker_s`` (billed seconds) and ``queue_wait_s`` (with its old
    name ``placement_s``) from KernelBox's ``execution`` envelope."""
    ex = p.get("execution") if isinstance(p.get("execution"), dict) else {}
    out = {}
    uuid = _at(ex, "gpu", "uuid")
    if isinstance(uuid, str) and uuid:
        hexes = re.sub(r"[^0-9a-fA-F]", "", uuid[4:] if uuid.upper().startswith("GPU-")
                       else uuid)
        if hexes:
            out["gpu_uuid"] = hexes[:8].lower()
    # a job never seen placed has its end as submit_to_placed_s (kernelbox batch_jobs.py): not a placement
    placed = _at(ex, "batch", "timeline", "placed") is True
    for key, val in (("worker_s", ex.get("worker_s")),
                     ("placement_s", _at(ex, "batch", "timeline", "submit_to_placed_s") if placed else None),
                     ("batch_glue_s", ex.get("batch_glue_s")),
                     ("seed_memo_s", ex.get("seed_memo_s"))):
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = val
    # KernelBox's own queue wait (submit to admitted), which placement_s (submit to placed) was read
    # as: an agent took a 4.7 s wait behind other jobs for a slow placement
    qw = ex.get("queue_wait_s")
    if isinstance(qw, (int, float)) and not isinstance(qw, bool):
        out["queue_wait_s"] = qw
    return out


_LAUNCH_KEYS = (("grid", "grid"), ("block", "block"), ("shmem", "smem"))
_HEAD_SHOWN = 8
_HEAD_OUTPUTS = 2


def _launch(p: dict) -> Optional[dict]:
    """``{grid, block, smem, from}``: what ran and which layer said it."""
    lz = p.get("launch") if isinstance(p.get("launch"), dict) else (
        _at(p, "run", "launch") if isinstance(_at(p, "run", "launch"), dict) else None)
    if lz is None:
        return None
    out = {mine: lz.get(theirs) for theirs, mine in _LAUNCH_KEYS
           if lz.get(theirs) is not None}
    lf = p.get("launch_from") if isinstance(p.get("launch_from"), dict) else {}
    src = {mine: lf[theirs] for theirs, mine in _LAUNCH_KEYS if lf.get(theirs)}
    if src:
        out["from"] = (next(iter(src.values())) if len(set(src.values())) == 1 else src)
    return out or None


def _output_heads(p: dict) -> Optional[dict]:
    """The first values of up to two output buffers."""
    outs = p.get("outputs")
    if not isinstance(outs, list):
        outs = _at(p, "patched", "outputs")
    if not isinstance(outs, list):
        return None
    rows = [o for o in outs if isinstance(o, dict) and isinstance(o.get("values"), list)]
    # outputs only, by the row's role or the plan's: a TMA plan's input buffers
    # look like outputs by their non-const type
    roles = {}
    for m in (p.get("params") or []):
        if isinstance(m, dict) and m.get("role"):
            roles[str(m.get("name"))] = m["role"]
            if m.get("param") is not None:
                roles[f"#{m['param']}"] = m["role"]
    def role(o):
        return (o.get("role") or roles.get(str(o.get("name")))
                or roles.get(f"#{o.get('param')}"))
    written = [o for o in rows if role(o) in ("output", "inout")]
    out = {}
    for o in written[:_HEAD_OUTPUTS]:
        vals = o["values"][:_HEAD_SHOWN]
        out[str(o.get("name") or o.get("param"))] = [
            _cut(v, 40) if isinstance(v, str) else v for v in vals]
    return out or None


def _plan(p: dict) -> Optional[dict]:
    # the named plan and shape point that ran (docs/PLAN_SWEEPS.md S1/S2)
    keys = ("name", "hash8", "shape", "project", "target")
    out = _pick(p.get("launch_plan"), keys) or _pick(_at(p, "run", "plan"), keys)
    ren = p.get("plan_args_renamed")
    if out is not None and isinstance(ren, list) and ren:
        # parameters the plan names otherwise, bound by position
        out["args_renamed"] = [f"{r.get('plan')}->{r.get('kernel')}"
                               for r in ren[:8] if isinstance(r, dict)]
    return out


def _defines_sides(p: dict) -> Optional[dict]:
    """A compare's two define sets ``{original, patched}`` when they differ.
    Per-side dicts when either names one, else the record's top level
    (``defines`` and ``ref_defines``); never mixed."""
    o_side, p_side = _at(p, "original", "defines"), _at(p, "patched", "defines")
    if o_side is not None or p_side is not None:
        orig, patched = o_side, p_side
    else:
        orig = p.get("ref_defines") or p.get("defines")
        patched = p.get("defines")
    if not orig and not patched:
        return None
    if orig == patched:
        return None
    return {"original": orig, "patched": patched}


def _power_line(t) -> Optional[str]:
    """``timing.power.line``, the one power line the serve computed, cut to the brief's width."""
    pw = t.get("power") if isinstance(t, dict) else None
    return _cut(pw.get("line")) if isinstance(pw, dict) and pw.get("line") else None


def _sanitizer(p: dict) -> Optional[str]:
    """The serve's sanitizer headline, else the report's status and error count, because the parser gives no
    headline for no output, a cut log or an error summary whose faults it could not read."""
    san = p.get("sanitizer") if isinstance(p.get("sanitizer"), dict) else {}
    if p.get("sanitizer_headline") or not san.get("status"):
        return _cut(p.get("sanitizer_headline"))
    n = san.get("error_count")
    return f"sanitizer status {san['status']}" + (f", {n} error(s) with no fault read" if n else "")


def _side_times_us(sides) -> Optional[dict]:
    """``{side: {median_us, min_us}}`` from a Compare's ``timing.compare.sides`` (the serve's
    rows, never recomputed), or None."""
    if not isinstance(sides, dict):
        return None
    out = {s: {k: row[k] for k in ("median_us", "min_us") if row.get(k) is not None}
           for s, row in sides.items() if isinstance(row, dict)}
    return {s: v for s, v in out.items() if v} or None


def _pool_overlap(t: dict) -> dict:
    """The brief's word on KernelBox's worker pool during the timed samples: pool_overlap true
    with its note, false when it was checked and clean, nothing when KernelBox did not say."""
    if t.get("pool_overlap"):
        return {"pool_overlap": True, "pool_note": _cut(t.get("pool_note"))}
    if t.get("pool_overlap") is False:
        return {"pool_overlap": False}
    return {}


_JUDGE_MAX = 8


def _judged_by(r: dict) -> str:
    """How a compare row was judged: "gpu" (every element, on the GPU server), "host" (every
    element came back), "digest" (equal whole-buffer digests, past a read-back window), "window"
    (only a read-back window) or "none"."""
    if r.get("whole_by"):
        return "gpu"
    compared = r.get("compared")
    if compared == "digest+window" and r.get("digest_equal") is True:
        return "digest"
    return {"full": "host", "none": "none"}.get(compared, "window")


def _judge_brief(p: dict) -> Optional[dict]:
    """How each judged buffer was judged, at most _JUDGE_MAX of them: ``by`` (:func:`_judged_by`;
    an expected's "gpu", "host" or "none" when it was not compared), its largest and RMS
    difference, and for a ``compare: "summary"`` run the rows whose argmax matched ("rows":
    "matched/rows"), or why no row was compared ("rows_error": a row length that does not divide
    the buffer). An unverified one says so. None when nothing was judged."""
    out: dict = {}
    rows = _at(p, "run", "compare") if p.get("mode") == "compare" else None
    for r in rows or ():
        if not isinstance(r, dict) or r.get("not_judged") or r.get("probe"):
            continue
        am = r.get("argmax_match") if isinstance(r.get("argmax_match"), dict) else None
        out[str(r.get("name"))] = {k: v for k, v in (
            ("by", _judged_by(r)),
            ("max_abs", r.get("max_abs_diff")), ("rms_err", r.get("rms_err")),
            ("rows", f"{am.get('matched')}/{am.get('rows')}" if am and "rows" in am else None),
            ("rows_error", _cut(am.get("error")) if am else None),
            ("unverified", True if r.get("unverified_beyond_window") else None),
            ("why", _cut(r.get("whole_unavailable")))) if v is not None}
    ev = p.get("expected_verdict") if isinstance(p.get("expected_verdict"), dict) else {}
    for name, v in (ev.get("outputs") or {}).items() if isinstance(ev.get("outputs"), dict) else ():
        if isinstance(v, dict) and name not in out:
            out[str(name)] = {k: x for k, x in (
                ("by", "none" if v.get("not_compared") else
                 "gpu" if v.get("source") != "host" else "host"),
                ("max_abs", v.get("max_abs")), ("rms_err", v.get("rms_err")),
                ("unverified", True if v.get("unverified_beyond_window") or v.get("not_compared")
                 else None)) if x is not None}
    if not out:
        return None
    names = sorted(out)
    brief = {n: out[n] for n in names[:_JUDGE_MAX]}
    if len(names) > _JUDGE_MAX:
        brief["_more"] = len(names) - _JUDGE_MAX
    return brief


def _ms(v) -> Optional[float]:
    return round(float(v) * 1000.0, 1) if isinstance(v, (int, float)) and not isinstance(v, bool) \
        else None


def _cost_brief(p: dict) -> Optional[dict]:
    """Where a run's time went, in ms: the worker's layout (``w:layout``) and its GPU-side
    reference compare (``w:reference_compare``), and ``gpu_held_ms``, the dispatch's time once the
    KernelBox queue admitted it. None when KernelBox said none of it."""
    ex = p.get("execution") if isinstance(p.get("execution"), dict) else {}
    wt = ex.get("worker_timings") if isinstance(ex.get("worker_timings"), dict) else {}
    dur, queue = ex.get("duration_s"), ex.get("queue_wait_s")
    held = (_ms(max(float(dur) - float(queue or 0.0), 0.0))
            if _ms(dur) is not None and (queue is None or _ms(queue) is not None) else None)
    out = {k: v for k, v in (("w:layout", _ms(wt.get("layout_s"))),
                             ("w:reference_compare", _ms(wt.get("reference_compare_s"))),
                             ("gpu_held_ms", held)) if v is not None}
    return out or None


def _brief_schedule(side) -> dict:
    """Keep each side's label even when its bytes and diagnostic lists are paged out."""
    return {k: short for k, fields in (("schedule_verdict", ("state",)),
                                      ("unverified_schedule", ("kind",)))
            if (short := _pick(_at(side, k), fields))}


def _brief_run(p: dict) -> dict:
    t = p.get("timing") if isinstance(p.get("timing"), dict) else {}
    ref = p.get("reference")
    # an unnamed default launch heads the brief: a brief reader must not miss it
    out = {"warning": _cut(p.get("warning"), _WARNING_MAX),
           # the timed cubin is the unproven line-split rewrite, not nvcc's compile
           "split_unproven": p.get("split_unproven") or None,
           # a state run under another version's launch plan
           "plan_warning": _cut(" ".join(str(m.get("warning") or "") for m in
                                         p.get("launch_plan_mismatch") or []
                                         if isinstance(m, dict)) or None, _WARNING_MAX),
           "verdict": _at(p, "outcome", "state"),
           # same_as "auto" held the run to the last one, whose outputs nobody checked: "identical" is no pass
           "same_as": ((f"{_at(p, 'same_as', 'state')} (vs the last run, unchecked)"
                        if _at(p, "same_as", "state") in ("identical", "differ")
                        else f"{_at(p, 'same_as', 'state')} (auto: not compared, same_as.why says why)")
                       if _at(p, "same_as", "auto") else _at(p, "same_as", "state")),
           # the determinism check: whether every later run gave the first run's bytes, and which differed
           "repeat": _pick(p.get("repeat"), ("runs", "stable", "unstable", "unstable_globals")),
           # whole buffers kept and hashed ("full"), or only the selection, with how to get them
           "readback_storage": _pick(p.get("readback_storage"), ("used", "side0_used", "note")),
           "outcome": _pick(p.get("outcome"), ("differ", "worst", "n", "sampled", "note")),
           # a pass's largest difference over the rows its verdict judged (run_outcome._worst_passing)
           "worst_error": (_at(p, "outcome", "worst_passing")
                           if _at(p, "outcome", "state") == "pass" else None),
           # a sanitized run's own answer, clean or its first fault, which "ran" does not say
           "sanitizer": _sanitizer(p),
           "sanitizer_original": (_sanitizer(p["original"])
                                  if _at(p, "original", "sanitizer", "status") == "errors" else None),
            # cv is a fraction (0.02 = 2 %)
           "time_us": t.get("median_us"), "cv_frac": t.get("cv"),
           # a timed compare's call, named for what side 0 was: the reference the reply names, else the original
           ("vs_ref" if isinstance(ref, dict) else "vs_original"): _verdict(t.get("compare")),
           **_brief_schedule(p),
           "reference": {**(_pick(ref, ("version_id", "kind", "function")) or {}),
                         **_brief_schedule(ref)} or None,
           # expected: false: the plan's [expected] was not checked, so a pass says nothing of it
           "expected_skipped": p.get("expected_skipped") or None,
           # a Compare's two sides: each pooled median and minimum, kept even when the reply is
           # cut, because a cut can leave timing behind an outline
           "side_times_us": _side_times_us(_at(t, "compare", "sides")),
           # a Compare's sides ran at different clocks or under different thermal conditions:
           # the serve's caveats, never a block (design section 9)
           "clock_caveat": _cut(_at(t, "compare", "clock_caveat")),
           "thermal_caveat": _cut(_at(t, "compare", "thermal_caveat"), NOTE_STR_MAX),
           "vs_previous": _verdict(t.get("prev")) or _cut(t.get("prev_why")),
           "discounted": _cut(t.get("discounted")),
           # a worker of KernelBox's pool started or exited inside the timed samples:
           # true with its note, false when checked and clean, absent when KernelBox did not say
           **_pool_overlap(t),
           # the serve's one power line (timing_verdict.power_block); never recomputed here
           "power": _power_line(t),
           # KernelBox's word that a single run's time is not a DRAM figure, and that its chained
           # launches started from the L2 the launch before left (timing_verdict.timing_block);
           # a compare's timing carries neither, so its brief is as it was
           "l2_note": _cut(t.get("l2_note"), NOTE_STR_MAX),
           "l2_between_launches": _cut(t.get("l2_between_launches"), NOTE_STR_MAX),
           "numscope": _pick(p.get("numscope"), ("judged", "build_note")),
           # patch 0 of an inline SASS kernel ran its active patch: said where an agent reads
           "patch_note": _cut(p.get("patch_note"), _WARNING_MAX),
           "role_warning": _cut(p.get("role_warning"), _ROLE_MAX),
           **_device(p), **_gpu_facts(p),
           "launch": _launch(p), "plan": _plan(p),
            # the -D set and its layer; a compare with different sets names both sides
           "defines": p.get("defines") or None,
           "defines_from": p.get("defines_from"),
           "defines_sides": _defines_sides(p),
           "output_head": _output_heads(p),
           # where the values past each head are (mcp_binding._cut_values)
           "values_cut": p.get("values_cut"),
            # ABBA rounds that failed: the call may stand on the rounds left
           "round_failures": _round_failures(p),
           "timing_withheld": _cut(p.get("timing_withheld")),
           # a phase-A run's id answers runs {run_id} only once its build's verify lands
           "persist_note": _cut(p.get("persist_note")) if p.get("persist_pending") else None,
           "judge": _judge_brief(p),
           "cost": _cost_brief(p),
           "run_id": p.get("run_id")}
    # quick is the first step of a small kernel only
    out["next"] = ("ktime {name, function, quick: true, summary_only: true}: where the "
                   "cycles go (a big kernel: ktime {check: true} first)" if t else "bench: true times it")
    # A buffer over the readback budget is checked whole by checks this server runs, because an
    # MCP agent has no KernelBox tool to send the items to itself. Only a check that covered a
    # buffer whole drops it: a compare row read in full (a packed output's compare reads only
    # its window), or a same_as that found its digest identical (never a probe it left out). same_as
    # "auto" compares with the last run, which nobody checked, so it drops no step.
    rb = [r for r in p.get("readback_truncated") or () if isinstance(r, dict)]
    cut = {str(r.get("name")) for r in rb}
    rows = _at(p, "run", "compare") if p.get("mode") == "compare" else None
    cut -= {r.get("name") for r in rows or () if isinstance(r, dict)
            and (r.get("compared") == "full"
                 or (r.get("compared") == "digest+window" and r.get("digest_equal") is True))}
    sa = p.get("same_as") if isinstance(p.get("same_as"), dict) else {}
    if sa.get("state") in ("identical", "differ") and not sa.get("auto"):
        cut -= set(sa.get("compared") or cut) - set(sa.get("differ") or ()) \
            - set(sa.get("unknown") or ()) - set(sa.get("ignored_probes") or ())
    # The plan's [expected] judged on the GPU over every element covered a buffer too: an agent
    # that saw the step after such a pass doubted it. The host judges only the
    # window (packed members included), so its rows never drop the step.
    ev = p.get("expected_verdict") if isinstance(p.get("expected_verdict"), dict) else {}
    outs = ev.get("outputs") if isinstance(ev.get("outputs"), dict) else {}
    count = {str(r.get("name")): r.get("count") for r in rb}
    cut -= {n for n in cut if isinstance(outs.get(n), dict) and outs[n].get("source") != "host"
            and outs[n].get("pass") is not None and not outs[n].get("not_compared")
            and not outs[n].get("unverified_beyond_window")
            and isinstance(outs[n].get("numel"), int) and isinstance(count.get(n), int)
            and outs[n]["numel"] >= count[n]}
    # Neither check reaches a pack member's tail, so only a whole readback of its side covers
    # it, and one the per-buffer cap or the result budget cut is cut again by any pick.
    packed: Dict[str, set] = {}
    for r in rb:
        if r.get("packed") and str(r.get("name")) in cut:
            how = "unpack" if r.get("read_back_cut") in ("buffer", "budget") else r["packed"]
            packed.setdefault(how, set()).add(str(r.get("name")))
    cut -= set().union(*packed.values())
    steps = [f"whole-buffer check of {', '.join(sorted(cut))[:80]}: run it again with "
             "same_as: <a trusted run_id>, which compares each whole buffer's sha256 digest, or "
             "with compare: true (input_checks adds input sets), which judges every element on "
             "the GPU"] if cut else []
    for how, names in sorted(packed.items()):
        steps.append(f"{', '.join(sorted(names))[:80]}: " + (
            "a packed buffer this large is cut by any readback, so unpack it (a plan without "
            "pack) and check it with same_as or compare: true" if how == "unpack" else
            f"run it again with readback_elements: {{{how}: \"100%\"}}, because a packed "
            "buffer is judged only as far as it is read back"))
    if steps:
        out["next"] = "; ".join(steps) + "; then " + out["next"]
    return out


_ROUND_FAILURES_MAX = 8


def _round_failures(p: dict) -> Optional[list]:
    """Each compare round that failed to launch or check, ``{round, side, why}``,
    from ``rounds_failed`` or the per-round rows. ``rounds_dropped`` alone
    cannot tell a failure from a balancing exclusion."""
    named = _at(p, "timing", "compare", "rounds_failed") or _at(p, "bench_rounds", "rounds_failed")
    rows = []
    if isinstance(named, list):
        rows = [r for r in named if isinstance(r, dict)]
    else:
        for holder in ("bench_rounds", "withheld_rounds_raw"):
            for it in _at(p, holder, "items") or ():
                if not isinstance(it, dict):
                    continue
                b = it.get("benchmark") if isinstance(it.get("benchmark"), dict) else {}
                v = b.get("verify") if isinstance(b.get("verify"), dict) else {}
                why = (it.get("why") or it.get("error") or b.get("error")
                       or ("expected_pass: false" if it.get("expected_pass") is False else None)
                       or ("ok: false" if it.get("ok") is False or v.get("ok") is False
                           else None))
                if why:
                    rows.append({"round": it.get("round"), "side": it.get("side"), "why": why})
    if not rows:
        return None
    out = [{k: (_cut(r[k], _STR_MAX) if isinstance(r.get(k), str) else r.get(k))
            for k in ("round", "side", "why") if r.get(k) is not None}
           for r in rows[:_ROUND_FAILURES_MAX]]
    if len(rows) > _ROUND_FAILURES_MAX:
        out.append({"more": len(rows) - _ROUND_FAILURES_MAX})
    return out


def _wait_line(ev: dict) -> Optional[str]:
    if not isinstance(ev, dict):
        return None
    from ..ktime_lens import wait_source_text
    w = ev.get("waiter") if isinstance(ev.get("waiter"), dict) else {}
    share = ev.get("share")
    # the numbers are the line's point: a long file or header name is cut, never them
    tail = (f": median {ev.get('median_cycles')} cy"
            + (f", {100 * share:.1f}% of the median warp" if isinstance(share, (int, float))
               else ""))
    head = f"{w.get('text') or '?'} ({w.get('pc') or '?'}) <- {wait_source_text(ev)}"
    return (_cut(head, max(_WAIT_MAX - len(tail), 40)) or "") + tail


_TIMES = "compare the versions' run {bench: true} times"


def _median_is(km: dict) -> str:
    """What the warp-lifetime median is and whether it compares with the
    previous ktime; the advice tail is never cut."""
    prev = km.get("previous_ktime") if isinstance(km.get("previous_ktime"), dict) else {}
    base = "one warp's entry-to-exit lifetime, not the kernel's time"
    if prev.get("comparable") is False:
        head = (f"NOT directly comparable with {prev.get('run_id')} (differs: "
                + ", ".join(map(str, prev.get("differs") or [])) + ")")
    elif prev.get("comparable") is None and prev:
        head = (f"can't tell if it compares with {prev.get('run_id')} (unknown: "
                + ", ".join(map(str, prev.get("unknown") or [])) + ")")
    else:
        return f"{base}; {_TIMES}"
    tail = f"; {_TIMES}"
    return (_cut(head, _STR_MAX - len(tail)) or "") + tail


def _last_instead(p: dict):
    """The note of a loops 'immediate' request that ran as 'last' (planner._plan_or_last), from a
    run's ``summary.selection`` or a plan's ``plan.capture.selection``, or None. A brief carries
    it whole, because the plan's warnings it would otherwise sit in are cut."""
    from ..ktime.driver.planner import LAST_INSTEAD
    for sl in (_at(p, "summary", "selection", "loops"),
               _at(p, "plan", "capture", "selection", "loops")):
        note = sl.get("note") if isinstance(sl, dict) else None
        if isinstance(note, str) and note.startswith(LAST_INSTEAD):
            return note
    return None


def _brief_ktime(p: dict) -> dict:
    if p.get("stage") == "ktime-check":
        return {}             # no capture, no run_id: no brief, since a check has none
    if p.get("stage") == "ktime-failure":
        fr = p.get("failed_run") if isinstance(p.get("failed_run"), dict) else {}
        from .failed_runs import verdict
        return {"run_id": p.get("run_id"), "verdict": verdict(fr, 160),
                "next": "failed_run.error, .hint and .detail are whole"}
    s = p.get("summary") if isinstance(p.get("summary"), dict) else {}
    km = s.get("key_metrics") if isinstance(s.get("key_metrics"), dict) else {}
    median_is = None
    if km.get("kernel_cycles_median") is not None:
        median_is = _median_is(km)
    head = s.get("headline")
    fx = km.get("overflow_fix") if isinstance(km.get("overflow_fix"), dict) else {}
    fix = fx.get("text") if isinstance(fx.get("text"), str) and fx["text"] else None
    if fix and isinstance(head, str):
        # FEEDBACK_c53 4: the overflow fix rides its own key, whole and once
        head = head.replace(" — " + fix, "")
    # the output gate's verdict on outputs it left unchecked (a brief carries only a count of
    # caveats); short, so an outlined brief keeps it while it is opened at all, and the reply's
    # top-level outputs_warning carries it at any cap (ktime_lens.with_lens_warning)
    from ..ktime.output_gate import outputs_line
    gate = outputs_line(s.get("caveats"))
    out = {"headline": _cut(head), **({"outputs": gate} if gate else {}), **_device(p)}
    if fix:
        out["overflow_fix"] = _cut(fix, _UNMEASURED_MAX)
    # the headline may be cut, so these ride their own keys (KTIME_FEEDBACK 2.1)
    lu = km.get("loop_uncaptured") if isinstance(km.get("loop_uncaptured"), dict) else {}
    if lu.get("warn") and lu.get("text"):
        out["loops_warning"] = _cut(lu["text"])
    fell = _last_instead(p)
    if fell:
        out["loops_fallback"] = fell  # whole: the same words as the warnings
    rw = km.get("register_wall") if isinstance(km.get("register_wall"), dict) else {}
    if rw.get("text") and not str(p.get("warning") or "").startswith(rw["text"]):
        # behind another warning the brief carries the wall whole
        out["register_wall"] = _cut(rw["text"], _UNMEASURED_MAX)
    um = km.get("unmeasured") if isinstance(km.get("unmeasured"), dict) else {}
    if um.get("text"):
        from ..ktime_coverage import cut_unmeasured  # keeps the NOP fix whole
        out["unmeasured"] = cut_unmeasured(um["text"], _UNMEASURED_MAX)
    from ..ktime.report import counts_text
    out.update({
           # how many planned points fired, waits were measured and marks were timed, as one line
           "counts": counts_text(km),
           "warp_lifetime_median_cy": km.get("kernel_cycles_median"),
           "median_is": median_is,
           "coverage": _pick(km.get("coverage"), ("captured", "total", "pct", "no_exit", "by")),
           "overhead": _cut(km.get("overhead")),
           # the instrumentation's exit block: its measured cost beside its settle
           "exit_block": _cut(km.get("exit_block")),
           "top_waits": [x for x in (_wait_line(ev) for ev in (s.get("evidence") or [])[:3])
                         if x] or None,
           "caveats": len(s.get("caveats") or []) or None,
           "plan": _pick(p.get("launch_plan"), ("name", "hash8", "shape")),
           "defines": p.get("defines") or None,
           "defines_from": p.get("defines_from"),
           "run_id": p.get("run_id")})
    # the lens's copy survives summary_only
    base_t = _at(p, "base_run", "timing")
    if isinstance(base_t, dict) and _power_line(base_t):
        # the timed base launch's power (ktime {time}), as a run's brief gives it
        out["power"] = _power_line(base_t)
    if isinstance(s.get("sides"), dict):
        # the per-side split (B200, B300); summary.sides_why says why a run has none
        from ..ktime_sides import text_line
        out["sides"] = text_line(s)
    nt = _not_timed(km.get("not_timed")
                    or _at(p, "ktime", "instrumentation_plan", "coverage"))
    if nt is not None:
        out["not_timed"] = nt
    out["next"] = ("ktime_report {run_id}: the digest; ktime_query {run_id, sql}: any "
                   "per-warp question")
    return out


_NOT_TIMED_MAX = 3


def _not_timed(cov) -> Optional[dict]:
    """D7 not-timed regions (docs/KTIME_PLAN.md D7.1) of a degraded build."""
    if not isinstance(cov, dict) or not cov.get("not_timed"):
        return None
    lines = []
    for r in cov["not_timed"]:
        pair = r.get("pair") if isinstance(r.get("pair"), dict) else {}
        ends = [(pair.get(e) or {}).get("pc") for e in ("producer", "consumer")]
        lines.append(_cut(f"{r.get('pc')} ({pair.get('rule')} {pair.get('kind')} "
                          f"{pair.get('reg') or '-'} {ends[0]}->{ends[1]}): "
                          f"{r.get('why')}"))
    out = {k: cov.get(k) for k in ("points_timed", "points_planned", "percent",
                                   "rounds", "rebuild_seconds")}
    out["regions"] = lines[:_NOT_TIMED_MAX] + (
        [f"+{len(lines) - _NOT_TIMED_MAX} more (instrumentation_plan.coverage)"]
        if len(lines) > _NOT_TIMED_MAX else [])
    return out


def _brief_profile(p: dict) -> dict:
    shares = _at(p, "profile_record", "stalls", "shares_pct")
    top = None
    if isinstance(shares, dict):
        ranked = sorted(((k, v) for k, v in shares.items() if isinstance(v, (int, float))),
                        key=lambda kv: -kv[1])[:3]
        top = dict(ranked) or None
    diff = p.get("diff") if isinstance(p.get("diff"), dict) else {}
    if not diff.get("comparable") and diff.get("codes") == ["reference_profile_missing"]:
        # an unprofiled pinned reference is not news on every profile
        diff = {}
    out = {"ncu": _pick(_at(p, "ncu", "summary"),
                        ("duration_ns", "compute_sm_pct", "dram_pct", "achieved_occupancy_pct",
                         "l1_hit_pct", "l2_hit_pct", "registers_per_thread")),
           "top_stalls_pct": top,
           "unknown_metrics": (_at(p, "ncu", "unknown_metrics") or None),
           # cut the error, never the hint (the fix)
           "vs_reference": (_cut(diff.get("headline")) if diff.get("comparable")
                            else "; ".join(x for x in (
                                _cut(diff.get("error"), 160),
                                diff.get("hint") if isinstance(diff.get("hint"), str)
                                else None) if x) or None),
           **_device(p), **_gpu_facts(p),
           "defines": p.get("defines") or None,
           "defines_from": p.get("defines_from"),
           "clock_note": p.get("clock_note"),
           "ncu_version": p.get("ncu_version"),
           # the headline says it too, but a long headline is cut before its end
           "ncu_version_note": diff.get("ncu_version_note") if diff.get("comparable") else None,
           "run_id": p.get("run_id")}
    if isinstance(p.get("sides"), dict):
        from .profile_sides import brief_line
        out["sides"] = brief_line(p["sides"])
    if p.get("persisted") is False:
        out["next"] = ("persisted: false, so no tool finds this profile's run_id. Profile "
                       "again once the build has a version")
    else:
        out["next"] = "profile_source {name, run_id}: the hottest SASS rows"
    return out


def _brief_trace(p: dict) -> dict:
    s = _at(p, "sasstrace", "summary")
    s = s if isinstance(s, dict) else (p.get("summary") if isinstance(p.get("summary"), dict)
                                       else {})
    out = {**_device(p), "headline": _cut(s.get("headline")), "records": s.get("records"),
           "warps_seen": s.get("warps_seen"),
           "lost": _pick(p.get("lost"), ("records", "of", "pct", "in_flight")),
           "page": _pick(p.get("page"), ("warp", "offset", "count", "total", "matched")),
           "run_id": p.get("run_id")}
    out["next"] = ("sass_trace_get {run_id, warp, offset}: more records"
                   + ("; lost.fix keeps them all" if p.get("lost") else ""))
    return out


def _vs_ref_counts(rows) -> Optional[dict]:
    """How many of a page's rows have each ``vs_ref.outputs`` answer (the page, not the
    sweep: ``rows_total`` says how many rows the sweep has)."""
    if not isinstance(rows, list):
        return None
    out: Dict[str, int] = {}
    for row in rows:
        v = row.get("vs_ref") if isinstance(row, dict) else None
        if isinstance(v, dict):
            out[str(v.get("outputs"))] = out.get(str(v.get("outputs")), 0) + 1
    return out


def _brief_sweep(p: dict) -> dict:
    """A sweep's verdict over its points (PLAN_SWEEPS S3): state, counts and
    ``score`` only when the whole population passed, else ``score_why`` whole;
    never a speedup without its reasons."""
    a = p.get("aggregate") if isinstance(p.get("aggregate"), dict) else {}
    score = a.get("score") if isinstance(a.get("score"), dict) else None
    out = {"verdict": a.get("state"), "points": a.get("points"),
           "counts": {k: a.get(k, 0) for k in
                      ("pass", "fail", "refused", "error", "unverified")},
           "score": score,
           "score_why": (None if score is not None
                         else list(a.get("score_why") or [])
                         or (["a sweep scores only with compare: true"]
                             if "score" not in a else None)),
           "worst": score.get("worst") if score else None,
           "rows_cut": p.get("rows_cut"),
           "dispatch_errors": (len(p["dispatch_errors"])
                               if isinstance(p.get("dispatch_errors"), list) else None),
           "store_note": _cut(p.get("store_note")),
           "gpu_held_ms": p.get("gpu_held_ms"), "queue_ms": p.get("queue_ms"),
           **({"batch_timing": p["batch_timing"]} if p.get("batch_timing") else {}),
           **_device(p), "sweep_id": p.get("sweep_id"),
           # the kernel axis and the reference row (PLAN_DEFINES.md §6): what varies, which
           # row the others are judged against, and how many of this page's rows match its
           # outputs (a capped reply or a sweep_get page holds only some of the rows)
           "axes": [ax.get("key") for ax in p["axes"] if isinstance(ax, dict)]
           if isinstance(p.get("axes"), list) else None,
           "reference": p.get("reference"),
           "vs_ref_on_this_page": (_vs_ref_counts(p.get("rows")) if p.get("reference")
                                   else None)}
    if isinstance(p.get("rows"), list):
        # an agent study: an agent at detail "brief" found the rows only by trying get_page /rows
        out["rows_get"] = (f"{len(p['rows'])} rows are this reply's rows: whole at detail "
                           "\"standard\" or \"full\", and at \"brief\" get_page "
                           "{handle: omitted.handle, path: \"/rows\"} reads them")
    out["next"] = p.get("next")
    return out


def _brief_pair(p: dict) -> dict:
    """A bench_pair's call (docs/SAME_BOARD_COMPARE.md section 4.3): b against a, the
    gate that left no call (why_code and why), the caveats, each side's time, the board."""
    t = p.get("timing") if isinstance(p.get("timing"), dict) else {}

    def side(s):
        got = _pick(p.get(s), ("function", "patch_id", "shape", "median_us", "min_us", "cv",
                               "iters"))
        # The side's notes are kept long enough to read, because the full side is bulk.
        # The l2_note is kept whole, so the reply's other copies point at this one (mcp_binding._once).
        notes = {k: _cut(_at(p, s, k), NOTE_STR_MAX) for k in ("patch_note", "l2_note")
                 if _at(p, s, k)}
        notes.update(_brief_schedule(p.get(s)))
        return dict(got or {}, **notes) if notes else got
    out = {"verdict": _at(p, "outcome", "state"),
           # a side's cubin is the unproven line-split rewrite, not nvcc's compile
           "split_unproven": p.get("split_unproven") or None,
           "call": t.get("call"), "delta_pct": t.get("delta_pct"),
           "noise_pct": t.get("noise_pct"), "rounds": t.get("rounds"),
           # D8: b faster only without its own slow launches reads PARITY, and this says why;
           # a side the dither could not reach is timed on the tick
           "tail_charge_us": t.get("tail_charge_us"), "dithered": t.get("dithered"),
           # a side slow on launches of its own, so both were judged on every launch
           "own_launches": t.get("own_launches"),
           "on_the_tick": t.get("on_the_tick"),
           "why_code": t.get("why_code"), "why": _cut(t.get("why")),
           "caveat": _cut(t.get("caveat")),
           "l2_caveat": _cut(t.get("l2_caveat"), NOTE_STR_MAX),
           "work_caveat": _cut(t.get("work_caveat")),     # WORK_DIFFERS_OPT_IN
           # PAIR_VOUCH: the sides a vouch checked, and where (never the timed launch)
           "vouched": t.get("vouched") or None, "vouch_not_run": t.get("vouch_not_run"),
           # whole: it is bounded (pair_verdict.VOUCH_WORDS_MAX), and a cut could drop "not at
           # the timed launch"
           "vouch_caveat": _cut(t.get("vouch_caveat"), NOTE_STR_MAX),
           "clock_caveat": _cut(t.get("clock_caveat")),
           "thermal_caveat": _cut(t.get("thermal_caveat"), NOTE_STR_MAX),
           "power": _power_line(t),
           "a": side("a"), "b": side("b"),
           "timing_withheld": _cut(p.get("timing_withheld")),
           # a worker of KernelBox's pool started or exited inside a side's samples
           **_pool_overlap(t),
           **_device(p), **_gpu_facts(p), "run_id": p.get("run_id")}
    out["next"] = ("bench_ledger {name, pair: run_id} reads this call back"
                   if p.get("run_id") else None)
    return out


# brief keys whose null value is the answer, kept
_NULL_KEEPS = {"sweep": ("score",), "sweep_get": ("score",), "bench_pair": ("call",),
               # a pending pair's result keeps its null call too (no other result brief has one)
               "run_result": ("call",)}


def _brief_power_get(p: dict) -> dict:
    """A run's stored power payload: which part, how big, and how to page it."""
    out = {"run_id": p.get("run_id"), "part": p.get("part"), "side": p.get("side"),
           "round": p.get("round")}
    if p.get("part") == "intervals":
        out.update(rows_total=p.get("rows_total"), row_range=p.get("row_range"),
                   columns=len(p.get("columns") or []))
        out["next"] = ("power_get {run_id, rows: [first, end], columns: [...]}: a slice of "
                       "the table")
    else:
        out.update(kind=p.get("kind"), series=p.get("series"))
    return out


def _brief_result(p: dict) -> dict:
    """A run's, profile's, ktime's or bench_pair's own brief, by the reply's shape."""
    if p.get("mode") == "pair":
        return _brief_pair(p)
    if isinstance(p.get("ncu"), dict) or "profile_record" in p:
        return _brief_profile(p)
    if p.get("stage") in ("ktime", "ktime-plan", "ktime-check") or "ktime" in p \
            or "ktime_wire" in p:
        return _brief_ktime(p)
    return _brief_run(p)


_BRIEFS: Dict[str, Callable[[dict], dict]] = {
    "run": _brief_run, "run_result": _brief_result,
    "ktime": _brief_ktime, "ktime_get": _brief_ktime,
    "profile": _brief_profile,
    "sass_trace": _brief_trace, "sass_trace_get": _brief_trace,
    "sweep": _brief_sweep, "sweep_get": _brief_sweep,
    "bench_pair": _brief_pair,
    "power_get": _brief_power_get,
}


def brief(tool: str, payload) -> Optional[dict]:
    """The ``brief`` of a successful reply of ``tool``, or None."""
    fn = _BRIEFS.get(tool)
    if fn is None or not isinstance(payload, dict) or payload.get("ok") is not True:
        return None
    keep = _NULL_KEEPS.get(tool, ())
    got = {k: v for k, v in fn(payload).items() if v is not None or k in keep}
    if payload.get("human_diff"):
        got = {"human_edits": "Read human_diff first. Treat the person's edits as intent to follow or extend. "
                "Read the state first, then the files, and copy its base token into your request. A stale request is refused; "
                "read human_diff and sources and redo it on the current code.", **got}
    if "plan_warning" not in got and isinstance(payload.get("launch_plan_mismatch"), list):
        # ktime, profile, sass_trace and trace say it as run's brief does
        pw = " ".join(str(m.get("warning") or "") for m in payload["launch_plan_mismatch"]
                      if isinstance(m, dict))
        if pw:
            got = {"plan_warning": _cut(pw, _WARNING_MAX), **got}
    if isinstance(payload.get("warning"), str) and payload["warning"] \
            and "warning" not in got:
        # a capture verb's own warning heads its brief too
        got = {"warning": _cut(payload["warning"], _WARNING_MAX), **got}
    return got if set(got) - {"next"} else None


def _lead_keys(payload: dict) -> list:
    return [k for k in payload if isinstance(k, str)
            and (k in _LEAD_FIXED or _LEAD_RE.match(k))]


def _warning_lead(payload):
    """``payload`` with its ``warning`` right after ok/stage (and a ktime run's
    ``schedule_label``, which leads)."""
    if not isinstance(payload, dict) or not payload.get("warning"):
        return payload
    out = {k: payload[k] for k in ("schedule_label", "ok", "stage") if k in payload}
    out["warning"] = payload["warning"]
    out.update((k, v) for k, v in payload.items() if k not in out)
    return out


def lead(tool: str, payload):
    """``payload`` reordered: schedule_label, ok, stage, warning, brief, lead keys, the rest.
    Another tool or a refusal keeps its order, with ``warning`` moved up."""
    if tool not in _BRIEFS or not isinstance(payload, dict) or "brief" in payload:
        return _warning_lead(payload)
    if payload.get("ok") is not True:
        # a failed reply keeps its own lead, then the role warning
        if not payload.get("role_warning"):
            return _warning_lead(payload)
        out = {k: payload[k] for k in _REFUSAL_LEAD if k in payload}
        out["role_warning"] = payload["role_warning"]
        out.update((k, v) for k, v in payload.items() if k not in out)
        return _warning_lead(out)
    # a ktime run measured on a changed or unverified build leads with its label
    out = {k: payload[k] for k in ("schedule_label", "ok", "stage") if k in payload}
    if payload.get("warning"):
        out["warning"] = payload["warning"]
    b = brief(tool, payload)
    if b:
        out["brief"] = b
    for k in _lead_keys(payload):
        out[k] = payload[k]
    for k, v in payload.items():
        if k not in out:
            out[k] = v
    return out


def pinned(tool: str, payload, nbytes: Callable[[object], int]) -> list:
    """Keys an over-cap outline keeps whole: ``brief``, and lead keys up to PIN_MAX."""
    if tool not in _BRIEFS or not isinstance(payload, dict):
        return []
    return ((["brief"] if "brief" in payload else [])
            + (["role_warning"] if payload.get("ok") is not True
               and payload.get("role_warning") else [])
            + [k for k in _lead_keys(payload) if nbytes(payload[k]) <= PIN_MAX])


# Detail levels, by the binding's ``detail`` key. An agent paged hundreds of
# outlines for a GPU uuid or worker_s, so:
#
#   brief     ok, stage, warning, brief, the lead keys, ``omitted``;
#   standard  (default) the head first, then the whole reply compacted: every
#             key and scalar stays; long lists keep a head and a ``$more``
#             marker, long strings say where the rest is, and each tool's known
#             bulk (_BULK) is named in ``omitted`` with a page handle;
#   full      the whole reply, paged by max_bytes.
#
# No scalar is ever dropped, except the UI_ONLY keys a cut reply leaves out (only full
# and a reply sent whole carry them). A refusal is never cut, and nothing is cut when
# the whole reply cannot be held for get_page.

DETAIL_KEY = "detail"
DETAIL_LEVELS = ("brief", "standard", "full")
DETAIL_DEFAULT = "standard"
# list items kept at "standard", then a {"$more": n, "path": pointer} marker
LIST_MAX = 8
STR_MAX = 300
NOTE_STR_MAX = 1200
# a reply at most this big goes whole at "standard"
STANDARD_WHOLE_MAX = 6 * 1024
# note-like keys: their strings are cut later, and a list of note strings is never capped. A fix line
# is one too: a SASS hazard's runs past 500 chars and ends with the instruction to follow.
_NOTE_RE = re.compile(r"(^|_)(warning|warnings|warn|note|notes|hint|hints|"
                      r"caveat|caveats|advice|why|reason|reasons|error|errors|"
                      r"headline|fix)$")
# What each tool's call asked for, kept whole at "standard".
_ANSWER = {
    "run": ("submit", "item"),
    "run_result": ("submit", "item", "summary", "points"),
    "ktime": ("summary", "points"),
    "ktime_get": ("summary", "points", "runs", "failed_run"),
    "sass_trace": ("page", "runs", "failed"), "sass_trace_get": ("page", "runs", "failed"),
    "sweep": ("rows",), "sweep_get": ("rows",),
}
# Known bulk by JSON-pointer pattern ("*" any key or index). Inside it a run of
# raw scalars over LIST_MAX or a wide table is left out and named; rows are
# capped, and every scalar, short string and short list around them stays.
_RUN_BULK = ("/outputs", "/original", "/patched", "/inputs", "/execution",
             "/benchmark", "/timing", "/run", "/bench_rounds", "/withheld_rounds_raw")
# a bench_pair's sides hold what a run's original and patched do
_PAIR_BULK = ("/a", "/b", "/outputs", "/execution", "/timing", "/bench_rounds",
              "/withheld_rounds_raw", "/vouch")     # PAIR_VOUCH: /vouch
_BULK = {
    "run": _RUN_BULK,
    "run_result": _RUN_BULK + ("/profile_record", "/ktime", "/a", "/b")
                  + ("/vouch",),    # PAIR_VOUCH
    "bench_pair": _PAIR_BULK,
    "power_get": ("/rows", "/column_meta", "/body"),
    "ktime": ("/ktime",), "ktime_get": ("/ktime",),
    "sass_trace": ("/sasstrace",), "sass_trace_get": ("/sasstrace",),
    "profile": ("/profile_record",),
    "propose_version": ("/inline_sass", "/kernels"),
    # a check's per-row table: 28.5 KiB for 120 rows, beside a verdict the reply states at the top
    "sass_textedit": ("/check",),
}
# a bulk-zone table wider than this is left out whole and named
_BULK_TABLE_KEYS = 64
# Per-round rows the reply already states at the top: left out whole after
# their qualifying scalars surface into nested_notes.
_ROW_TABLES = ("/bench_rounds/items", "/withheld_rounds_raw/items")
_LIST_LONG = {"/kernels": 64}


def detail_tools() -> tuple:
    """Tools taking ``detail``: every briefed tool, propose_version (whose
    ``brief: true`` is the old spelling) and sass_textedit (whose check is cut)."""
    return tuple(_BRIEFS) + ("propose_version", "sass_textedit")


def _note_like(key) -> bool:
    return isinstance(key, str) and bool(_NOTE_RE.search(key))


def _sized(v, nbytes) -> int:
    try:
        return nbytes(v)
    except Exception:
        return 1 << 30


def _ptr_key(k) -> str:
    return str(k).replace("~", "~0").replace("/", "~1")


def _matches(ptr: str, pattern: str) -> bool:
    a, b = ptr.split("/")[1:], pattern.split("/")[1:]
    return len(a) == len(b) and all(y == "*" or x == y for x, y in zip(a, b))


def _cut_str(s: str, n: int, ptr: str) -> str:
    if len(s) <= n:
        return s
    return s[:n] + f"… [{len(s)} chars: get_page {ptr}]"


def _wire_size(v, nbytes) -> int:
    """Bytes as sent: big ints as decimal strings (rsi_core.exact_ints)."""
    try:
        return nbytes(exact_ints.stringify(v)[0])
    except Exception:
        return _sized(v, nbytes)


# keys whose scalars still surface from a table left out whole
_SURFACE_RE = re.compile(r"(^|_)(warning|warnings|warn|note|notes|hint|caveat|caveats|"
                         r"reason|reasons|error|errors|headline|coverage|missing|state|"
                         r"status|code|partial|truncated|lost|overrun|guard|refused|"
                         r"why|withheld|unchecked)$")
# a flag that is news only when False (a failed round's verify.ok)
_SURFACE_FALSE_RE = re.compile(r"(^|_)(ok|pass|passed|valid|verified)$")
_SURFACE_MAX = 24
_SURFACE_DEPTH = 6


# Failure keys: they never count against _SURFACE_MAX, so informational notes
# cannot hide a round's illegal address.
_FAILURE_RE = re.compile(r"(^|_)(why|error|errors|refused|withheld|unchecked)$")
_SURFACE_FAIL_MAX = 64


def _put_surfaced(found: dict, p: str, x, failure: bool) -> None:
    if failure:
        fails = found.setdefault("$failures", 0)
        if fails < _SURFACE_FAIL_MAX:
            found[p] = x
            found["$failures"] = fails + 1
        else:
            found["more_failures"] = found.get("more_failures", 0) + 1
        return
    n = sum(1 for q in found if not q.startswith(("$", "more"))) - found.get("$failures", 0)
    if n < _SURFACE_MAX:
        found[p] = x
    else:
        found["more"] = found.get("more", 0) + 1


def _surface(value, ptr: str, found: dict, depth: int = 0,
             hot: bool = False, hot_fail: bool = False) -> None:
    """The qualifying scalars inside a table about to be left out, by pointer,
    into ``found``. Notes are bounded at _SURFACE_MAX ("more"), failures in their
    own tier of _SURFACE_FAIL_MAX ("more_failures"). ``hot``: under a qualifying
    key, so list items qualify too. The caller drops "$failures"."""
    if depth > _SURFACE_DEPTH:
        return
    items = (value.items() if isinstance(value, dict)
             else enumerate(value) if isinstance(value, list) else ())
    for k, x in items:
        p = f"{ptr}/{_ptr_key(k)}"
        in_list = isinstance(value, list)
        qual = (isinstance(k, str) and bool(_SURFACE_RE.search(k))) or (hot and in_list)
        # a failure key's list items stay in the failure tier
        fail = (isinstance(k, str) and bool(_FAILURE_RE.search(k))) or (hot_fail and in_list)
        if isinstance(x, (dict, list)):
            _surface(x, p, found, depth + 1, hot=qual and isinstance(x, list),
                     hot_fail=fail and isinstance(x, list))
        elif x is False and isinstance(k, str) and _SURFACE_FALSE_RE.search(k):
            _put_surfaced(found, p, False, True)
        elif qual and x not in (None, "", False):
            _put_surfaced(found, p, _cut_str(x, NOTE_STR_MAX, p)
                          if isinstance(x, str) else x, fail)


def compact(value, ptr: str, *, bulk=(), whole=(), omitted: dict, nbytes,
            note: bool = False, in_bulk: bool = False, surfaced: Optional[dict] = None):
    """``value`` at ``ptr`` as a standard reply carries it: every key and scalar
    kept, long lists cut with a ``$more`` marker, long strings cut, ``whole``
    pointers untouched. In a ``bulk`` zone, raw scalar runs and wide tables are
    left out and named in ``omitted`` (pointer -> wire bytes)."""
    if ptr in whole:
        return value
    in_bulk = in_bulk or any(_matches(ptr, b) for b in bulk)
    if isinstance(value, str):
        return _cut_str(value, NOTE_STR_MAX if note else STR_MAX, ptr)
    if isinstance(value, dict):
        if in_bulk and ptr in ("/a/schedule_verdict", "/b/schedule_verdict") and "header" in value:
            # Each pair side already gives the digest. Keep its label and page the full explanation.
            omitted[ptr] = _wire_size(value, nbytes)
            value = {k: value[k] for k in ("state", "line") if k in value}
        if in_bulk and len(value) > _BULK_TABLE_KEYS:
            # surface its qualifying scalars before dropping it
            if surfaced is not None:
                _surface(value, ptr, surfaced)
            omitted[ptr] = _wire_size(value, nbytes)
            return {"$omitted": omitted[ptr], "path": ptr, "keys": len(value)}
        return {k: compact(v, f"{ptr}/{_ptr_key(k)}", bulk=bulk, whole=whole,
                           omitted=omitted, nbytes=nbytes, note=_note_like(k),
                           in_bulk=in_bulk, surfaced=surfaced)
                for k, v in value.items()}
    if isinstance(value, list):
        if ptr in _ROW_TABLES and value:
            if surfaced is not None:
                _surface(value, ptr, surfaced)
            omitted[ptr] = _wire_size(value, nbytes)
            return {"$omitted": omitted[ptr], "path": ptr, "items": len(value)}
        if note and all(isinstance(x, str) for x in value):
            cap = len(value)
        else:
            cap = _LIST_LONG.get(ptr, LIST_MAX)
            # a long run of raw numbers is left out; rows and strings are capped
            if in_bulk and len(value) > cap \
                    and not any(isinstance(x, (dict, list, str)) for x in value):
                omitted[ptr] = _wire_size(value, nbytes)
                return {"$omitted": omitted[ptr], "path": ptr, "items": len(value)}
        out = [compact(x, f"{ptr}/{i}", bulk=bulk, whole=whole, omitted=omitted,
                       nbytes=nbytes, note=note, in_bulk=in_bulk, surfaced=surfaced)
               for i, x in enumerate(value[:cap])]
        if len(value) > cap:
            out.append({"$more": len(value) - cap, "path": ptr, "offset": cap})
        return out
    return value


def _standard(payload: dict, head: dict, tool: str, nbytes, hold, *,
              asked=()) -> Optional[dict]:
    """``head``, then ``payload`` compacted, and ``omitted`` with a page handle;
    None when the whole reply cannot be held (then nothing may be cut)."""
    omitted: dict = {}
    # the tool's answer, keys asked for by name and the default-launch block ride whole
    whole = {"/" + _ptr_key(k) for k in _ANSWER.get(tool, ()) + tuple(asked)
             + ("default_launch", "launch_plan_mismatch", "human_diff", "sources")}
    surfaced: dict = {}
    body = compact({k: v for k, v in payload.items() if k not in head}, "",
                   bulk=_BULK.get(tool, ()), whole=whole, omitted=omitted,
                   nbytes=nbytes, surfaced=surfaced)
    out = dict(head, **body)
    surfaced.pop("$failures", None)
    if surfaced:
        out["nested_notes" if "nested_notes" not in out else "detail_nested_notes"] = surfaced
    if out == payload:
        return payload
    handle = hold(payload) if hold is not None else None
    if not handle:
        return None
    # an outline of this reply may page the whole one (mcp_binding._detail_handle)
    om = {"handle": handle, "level": "standard",
          "get": 'get_page {handle, path, offset?}; detail: "full" for all'}
    if omitted:
        om["keys"] = omitted
    out["detail_omitted" if "omitted" in out else "omitted"] = om
    return out


def _point_brief_at_whole(out: dict, key: str) -> None:
    """At detail "brief", ``out[key]`` rides whole beside the brief, so the brief's copy (its first
    _ROLE_MAX chars, about 600 bytes a run) becomes a pointer that keeps the copy's head words:
    an agent study measured a brief run reply at about 2.5k tokens. Only a copy of that very text, and
    only when the pointer is shorter."""
    b, whole = out.get("brief"), out.get(key)
    cut = b.get(key) if isinstance(b, dict) else None
    if not (isinstance(whole, str) and isinstance(cut, str)
            and (cut == whole or cut.endswith("…") and whole.startswith(cut[:-1]))):
        return
    lead_words = whole.split(": ", 1)[0]
    ptr = (f"{lead_words if len(lead_words) <= 160 else lead_words[:159] + '…'}: "
           f"the whole warning, with what to do, is {key} beside this brief")
    if len(ptr) < len(cut):
        out["brief"] = dict(b, **{key: ptr})


#: the tools whose replies carry a ktime run's ``schedule`` summary beside its label; any
#: other tool's ``schedule`` key means something else and goes to ``omitted`` as it always did
_SCHEDULE_TOOLS = ("ktime", "ktime_get")


def _brief_only(payload: dict, head: dict, nbytes, hold, tool: str) -> Optional[dict]:
    """detail "brief": ``head``, the lead keys and the warnings; the rest named
    in ``omitted`` (None: the whole reply cannot be held)."""
    out = dict(head)
    left = {}
    lead = set(_lead_keys(payload)) | set(_LEAD_FIXED)
    kept = ("default_launch", "launch_plan_mismatch", "role_warning", "storage_warning",
            "outputs_warning", "hint", "warnings") + (("schedule",) if tool in _SCHEDULE_TOOLS else ())
    for k, v in payload.items():
        if k in out:
            continue
        if k in lead or k in kept:
            out[k] = v
        else:
            left[str(k)] = _sized(v, nbytes)
    _point_brief_at_whole(out, "role_warning")
    # a run listing (ktime_get list_only) keeps each labelled run's label in the brief,
    # beside its run id, though its rows go to ``omitted``. Only a reply's own run leads with its
    # label (schedule_label): another run's never comes first, and a stored run's reply leaves the
    # artifact's other runs, labels and all, in ``omitted``.
    labels = [{"run_id": r.get("run_id"), "schedule": r.get("schedule"),
               "schedule_label": r["schedule_label"]}
              for r in (payload.get("runs") if "runs" in left else None) or ()
              if isinstance(r, dict) and r.get("schedule_label")]
    if labels and payload.get("stage") == "ktime-list":
        out["schedule_labels"] = labels
    if not left:
        return out
    handle = hold(payload) if hold is not None else None
    if not handle:
        return None
    out["detail_omitted" if "omitted" in out else "omitted"] = {
        "keys": left, "handle": handle,
        "get": 'get_page {handle, path: "/<key>"} reads one; detail: "full" answers it all'}
    return out


_SIDE_KEYS = ("median_us", "mean_us", "cv", "iters", "worker_s", "seed_s", "benchmark_s")
_SIDE_WORKER_KEYS = ("worker_s", "seed_s", "benchmark_s", "container_total_s")


def _side_times(p: dict) -> Optional[dict]:
    """A compare's per-side times and GPU-seconds: ``timing.compare.sides``,
    else each side's worker timings; never the per-launch items."""
    out = {}
    sides = _at(p, "timing", "compare", "sides")
    if isinstance(sides, dict):
        for side in ("original", "patched"):
            got = _pick(sides.get(side), _SIDE_KEYS)
            if got:
                out[side] = got
    if not out:
        for side in ("original", "patched"):
            wt = _at(p, side, "worker_timings")
            if not isinstance(wt, dict):
                wt = _at(p, side, "execution", "worker_timings")
            got = {**(_pick(_at(p, side, "benchmark"), ("median_us", "mean_us", "cv",
                                                         "iters")) or {}),
                   **(_pick(wt, _SIDE_WORKER_KEYS) or {})}
            if got:
                out[side] = got
    return out or None


# Keys a run reply carries for the web UI and the timing ledger, not for an agent: pair_verdict's
# work key, which an agent reads as the ledger's verdict instead (bench_ledger), and the outcome's
# tolerance block, the text every page prints (run_outcome.tolerance_in_force), whose numbers the
# reply's compare rows and verdict predicate already carry. A reply that brief or standard cuts leaves
# them out without naming them, so they cost it no bytes; a reply sent whole (full, small, or one
# that cannot be held) keeps them. The outcome's word stays, because it is the result's one wording.
UI_ONLY = ("/work_key", "/run/work_key", "/a/work_key", "/b/work_key", "/outcome/tolerance")


def _without_ui_only(led: dict) -> dict:
    """``led`` without the UI_ONLY keys (a copy only when one is there)."""
    out = led
    for ptr in UI_ONLY:
        parts = ptr.strip("/").split("/")
        box = out
        for k in parts[:-1]:
            box = box.get(k) if isinstance(box, dict) else None
        if not isinstance(box, dict) or parts[-1] not in box:
            continue
        out = dict(out) if out is led else out
        if len(parts) == 1:
            del out[parts[0]]
        else:
            out[parts[0]] = {k: v for k, v in out[parts[0]].items() if k != parts[-1]}
    return out


def at_detail(tool: str, payload, level: str, nbytes, hold=None, asked=()):
    """``payload`` at ``level``. ``nbytes`` sizes a value as sent; ``hold`` keeps
    the whole reply for get_page and returns its handle (None: send it whole);
    ``asked`` keys ride whole."""
    if level == "full" or not isinstance(payload, dict):
        return payload
    # a check is whole: every blocker at once
    if payload.get("ok") is not True or payload.get("pending") \
            or payload.get("upgrade_token") or payload.get("dry_run") \
            or payload.get("stage") == "ktime-check":
        return payload
    if tool == "sass_textedit":
        # only a check is cut: a dump's text and an apply's facts are the answer
        if payload.get("op") != "check":
            return payload
        led, head = payload, {k: payload[k] for k in ("ok", "stage", "verdict") if k in payload}
        if level == "brief":
            got = _brief_only(led, head, nbytes, hold, tool)
            return led if got is None else got
    elif tool == "propose_version":
        if level == "brief":
            from .mcp_binding import brief_build_reply
            return brief_build_reply(payload)
        led, head = payload, {k: payload[k] for k in ("ok", "stage") if k in payload}
    elif tool in _BRIEFS:
        led = lead(tool, payload)
        head = {k: led[k] for k in ("schedule_label", "ok", "stage", "warning", "brief")
                if k in led}
        if level == "brief":
            got = _brief_only(_without_ui_only(led), head, nbytes, hold, tool)
            return led if got is None else got
        st = _side_times(led)
        # an ABBA compare's sides stay in place; side_times would repeat them
        if st and "side_times" not in led \
                and not isinstance(_at(led, "timing", "compare", "sides"), dict):
            head["side_times"] = st
    else:
        return payload
    # the UI keys cost a cut reply nothing, so they do not count toward whether it is cut
    slim = _without_ui_only(led)
    if _sized(slim, nbytes) <= STANDARD_WHOLE_MAX:
        return led
    got = _standard(slim, head, tool, nbytes, hold, asked=asked)
    # nothing cut (slim came back as is) or nothing held: the reply goes whole, its UI keys too
    return led if got is None or got is slim else got


# Bookkeeping notes a brief skips. Not "unroll1:": those are diagnostics.
BORING_NOTE = ("restored", "split ", "verified")


def build_notes(p: dict) -> tuple:
    """``(news, bookkeeping count)``: warnings, then notes that are not bookkeeping."""
    from .inline_sass_build import without_done_patch_note
    news = [str(x) for x in (p.get("warnings") or [])]
    notes = [str(x) for x in without_done_patch_note(p.get("notes") or [], p)]
    news += [x for x in notes if not x.startswith(BORING_NOTE)]
    return news, sum(1 for x in notes if x.startswith(BORING_NOTE))

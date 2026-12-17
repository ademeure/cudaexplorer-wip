"""The ktime lens: the agent-facing headline, key metrics, evidence and caveats of a capture."""
from __future__ import annotations

import collections
import hashlib
import json
from typing import Optional

from .ktime.model import coded_warnings, row_ref
from .ktime_activity import MAX_POINTS as _MAX_TABLE_POINTS


_WAIT_KINDS = ("sb_wait", "mbar_wait", "bar")    # the only kinds that can measure "no wait"


_JOIN_NAMED = 3     # producers a lens row names before "+N more"
# a point producer's file and header frame beside its line (serve/ktime_refusals.py:user_producer_lines)
_SITE_KEYS = ("file", "inlined_from")


def _join_producers(top: dict, point: Optional[dict]) -> dict:
    """A scoreboard join's producers for its lens row, or {} for one producer or none.

    The ranking names no single producer when a wait joins several, so without these the row
    printed '?' for what was often the headline wait.
    """
    prods = [p for p in ((point or {}).get("producers") or []) if isinstance(p, dict)]
    n = int(top.get("producer_count") or len(prods))
    if n < 2 or not prods:
        return {}
    from .ktime.report import opcode_of
    out = {"producer_count": n,
           "producers": [{"text": p.get("text"), "pc": p.get("pc"), "line": p.get("line"),
                          **{k: p[k] for k in _SITE_KEYS if p.get(k) is not None}}
                         for p in prods[:_JOIN_NAMED]],
           "producer_lines": sorted({p["line"] for p in prods
                                     if isinstance(p.get("line"), int)})}
    # each line with its file, when the serve placed them: a header's line is the header's
    sites = sorted({(p["file"], p["line"]) for p in prods
                    if isinstance(p.get("line"), int) and isinstance(p.get("file"), str)})
    if sites:
        out["producer_sites"] = [{"file": f, "line": ln} for f, ln in sites]
    out["producer_ops"] = list(dict.fromkeys(opcode_of(p.get("text"))
                                             for p in prods if p.get("text")))
    return out


def wait_source_text(ev: dict) -> str:
    """What one lens evidence row waited ON, in words (printed after ``<-``)."""
    prod = str(ev.get("producer") or "").strip()
    if prod:
        from .ktime.where import line_words
        where = line_words(ev.get("producer_line") or None, ev.get("producer_file"),
                           ev.get("producer_inlined_from"))
        return f"{prod} ({where})" if where else prod
    from .ktime.report import opcode_of
    waiter = ev.get("waiter") if isinstance(ev.get("waiter"), dict) else {}
    at = (f"{opcode_of(waiter.get('text')) or 'the waiting row'}"
          + (f" ({waiter['pc']})" if waiter.get("pc") else ""))
    kind = ev.get("kind")
    named = [p for p in (ev.get("producers") or []) if isinstance(p, dict)]
    n = int(ev.get("producer_count") or 0)
    if n > 1 and named:
        ops = ev.get("producer_ops") or []
        pcs = [str(p.get("pc") or "?") for p in named]
        if len(ops) == 1:
            rows = f"{ops[0]} at {', '.join(pcs)}"
        else:
            rows = ", ".join(f"{opcode_of(p.get('text')) or '?'} {pc}" for p, pc in zip(named, pcs))
        more = f", +{n - len(named)} more" if n > len(named) else ""
        return f"join of {n} producers: {rows}{more}{_join_lines_text(ev)}"
    if kind == "bar":
        return f"the CTA's other warps (barrier {at})"
    if kind == "mbar_wait":
        return f"the mbarrier's arrivals (wait {at})"
    if n > 1:
        return f"join of {n} producers (ktime-get --points names them)"
    return f"an unattributed producer (the wait at {at})"


def _join_lines_text(ev: dict) -> str:
    """`` (line 5)``, `` (lines 5, 7)`` or, with their files, `` (lines 5, 7 of k.cu; line 439 of
    sm_30_intrinsics.hpp)``: a join's producer lines, at most four per file."""
    def lines_of(lines) -> str:
        shown = ", ".join(str(x) for x in lines[:4]) + (", ..." if len(lines) > 4 else "")
        return f"line {shown}" if len(lines) == 1 else f"lines {shown}"
    by_file: dict = {}
    for site in ev.get("producer_sites") or ():
        if isinstance(site, dict) and site.get("file") and site.get("line") is not None:
            by_file.setdefault(site["file"], []).append(site["line"])
    if by_file:
        return " (" + "; ".join(f"{lines_of(ls)} of {f}" for f, ls in by_file.items()) + ")"
    lines = list(ev.get("producer_lines") or [])
    return f" ({lines_of(lines)})" if lines else ""


# said beside key_metrics.kernel_cycles_median: agents compared it across versions whose warps did
# other work
LIFETIME_NOTE = ("kernel_cycles_median is one warp's entry-to-exit lifetime in cycles "
                 "(the median over the timed warps), not the kernel's time: it compares "
                 "across versions only when grid, block and work per warp match. The "
                 "kernel's time: run {bench: true} (timing.median_us).")


def _count(*values) -> Optional[int]:
    """The first of ``values`` that is a count (an int >= 0), or None."""
    return next((v for v in values if isinstance(v, int) and not isinstance(v, bool) and v >= 0),
                None)


def pct_of(n: int, d: int):
    """``100 * n / d`` to 0.1, but two significant digits where rounding would say 0 or 100 falsely."""
    if not d:
        return None
    v = 100.0 * n / d
    r = round(v, 1)
    if r == 0 and n > 0:
        return float(f"{v:.2g}")
    if r == 100 and n < d:
        return round(100.0 - float(f"{100.0 - v:.2g}"), 10)
    return r


def warp_coverage(doc: dict) -> dict:
    """``{captured, total, pct, by, no_exit?, more?}``: how many of the grid's warps the capture
    timed, and what chose them.

    Counted from the engine's recorded selection and the document's totals, never from a stored
    warp index.
    """
    s = doc.get("summary") or {}
    wf = (s.get("selection") or {}).get("warps") or {}
    warps = doc.get("warps") or []
    total = _count(wf.get("total"), doc.get("warps_total"))
    excluded = _count(doc.get("warps_excluded_by_filter"), wf.get("excluded_by_filter"))
    # held: the warps the capture holds (a hang's: the ones that entered)
    held = (total - excluded if total is not None and excluded is not None
            else len(warps))
    if total is None:
        total = held
    # exited: held and stamped at an exit
    exited = _count(wf.get("captured"), doc.get("warps_captured"))
    if exited is None and len(warps) == held:
        # A hang's warps say which slots fired, so an exit point's own stamp counts too: a guarded EXIT with
        # no free vector predicate stores its stamp and lane count but no exit id
        # (a slot is a whole number from 0: a malformed point names none, never an index from the end)
        exit_slots = (sorted({s for p in doc.get("points") or [] if isinstance(p, dict) and p.get("kind") == "exit"
                              and isinstance(p.get("slots"), list)
                              for s in p["slots"] if type(s) is int and s >= 0})
                      if doc.get("capture_mode") == "hang" else [])

        def stamped(w) -> bool:
            fired = w.get("fired") if isinstance(w.get("fired"), list) else []
            return bool(w.get("exit_id")) or any(s < len(fired) and bool(fired[s]) for s in exit_slots)
        exited = sum(1 for w in warps if isinstance(w, dict) and stamped(w))
    if exited is None:
        exited = held
    coded = doc.get("warnings_coded")
    if not isinstance(coded, list):
        coded = coded_warnings(doc.get("warnings"))
    codes = {w.get("code") for w in coded if isinstance(w, dict) and isinstance(w.get("code"), str)}
    flt = wf.get("filter") if isinstance(wf.get("filter"), dict) else {}
    ctas = flt.get("ctas") if isinstance(flt.get("ctas"), list) else None
    more = None
    hs = doc.get("hang") if isinstance(doc.get("hang"), dict) else {}
    nc = hs.get("not_captured") if isinstance(hs.get("not_captured"), dict) else None
    if nc and isinstance(nc.get("captured_ctas"), list) and len(nc["captured_ctas"]) == 2:
        # a hang build narrowed to the first CTAs: no warp filter, which hang refuses
        by = f"the read-back budget kept CTAs {nc['captured_ctas'][0]}..{nc['captured_ctas'][1]}"
        more = str(nc.get("fix") or "readback_bytes raises the budget")
    elif "warp_buffer_budget" in codes:
        by = ("the read-back budget kept "
              + (f"CTAs {ctas[0]}..{ctas[-1]}" if ctas else "the first CTAs"))
        more = ("readback_bytes raises the budget; warps.ctas or warps.early picks other warps")
    elif flt:
        by = "the request's warps filter " + json.dumps(flt, separators=(",", ":"))[:120]
    elif doc.get("capture_mode") == "hang":
        by = (f"{total - held} never entered before the watchdog" if held < total
              else "every warp entered")
    elif held >= total:
        by = "every warp"
    else:
        by = "not stated by the capture"
    out = {"captured": exited, "total": total, "pct": pct_of(exited, total), "by": by}
    if exited < held:
        # held but never stamped at an exit (a hang, a guarded EXIT not taken): in no median
        out["no_exit"] = held - exited
        out["by"] = by + f"; {held - exited} reached no exit stamp"
    if more:
        out["more"] = more
    return out


def coverage_suffix(cov: dict) -> str:
    """What the lens headline adds for a capture that timed part of the grid, or ""."""
    if not (isinstance(cov.get("captured"), int) and isinstance(cov.get("total"), int)
            and cov["captured"] < cov["total"]):
        return ""
    return (f" — over {cov['captured']:,} of {cov['total']:,} warps "
            f"({cov['pct']:g}%; {cov['by']})")


def _grid_block(launch) -> Optional[tuple]:
    if not isinstance(launch, dict):
        return None
    out = []
    for k in ("grid", "block"):
        v = launch.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            v = [v]
        if not isinstance(v, list) or not v:
            return None
        out.append(tuple((list(v) + [1, 1, 1])[:3]))
    return tuple(out)


def _quick_of(row: dict):
    q = row.get("quick")
    if not isinstance(q, bool):
        q = (row.get("key_metrics") or {}).get("quick")
    return q if isinstance(q, bool) else None


def _str_of(key: str):
    return lambda row: row.get(key) if isinstance(row.get(key), str) and row.get(key) else None


def schedule_kernel(row: dict):
    """The kernel a run timed, from its catalog row: "yours" for a run without a label
    (as every run from before the schedule key), else ``(schedule used, schedule_digest)``, so a
    changed or unverified run compares only with one built under the same value with exactly the
    same changed rows and forced pairs; None for a labelled row without both (not known)."""
    if not row.get("schedule_label"):
        return "yours"
    used, digest = row.get("schedule"), row.get("schedule_digest")
    return (used, digest) if used and digest else None


def _schedule_fact(row: dict):
    kernel = schedule_kernel(row)
    return " ".join(kernel) if isinstance(kernel, tuple) else kernel


# what two captures must share for their warp-lifetime medians to compare: (name, reader); the
# schedule is ktime_diff's fact (schedule_kernel), so the two never disagree on a pair
_LIFETIME_FACTS = (
    ("grid", lambda row: (_grid_block(row.get("launch")) or (None, None))[0]),
    ("block", lambda row: (_grid_block(row.get("launch")) or (None, None))[1]),
    ("gpu_type", _str_of("gpu_type")),
    ("capture_mode", _str_of("capture_mode")),
    ("inputs", _str_of("inputs_key")),         # args and dims (run_digests.inputs_key)
    ("quick", _quick_of),
    ("schedule", _schedule_fact),
)


def _shown(v) -> str:
    return str(list(v)) if isinstance(v, tuple) else str(v)


def _lifetime_note(prev: dict, mine: dict) -> dict:
    differs, unknown, shown = [], [], []
    for name, read in _LIFETIME_FACTS:
        a, b = read(prev), read(mine)
        if a is None or b is None:
            unknown.append(name)
        elif a != b:
            differs.append(name)
            shown.append(f"{name} {_shown(a)} -> {_shown(b)}")
    pid = prev.get("id")
    rec = {"run_id": pid, "comparable": False if differs else None if unknown else True}
    if differs:
        rec["differs"] = differs
    if unknown:
        rec["unknown"] = unknown
    if rec["comparable"] is True:
        return {"previous_ktime": rec}
    if differs:
        warn = (f"NOT directly comparable with {pid}, the previous ktime of this kernel: "
                + "; ".join(shown)
                + (f" (and unrecorded: {', '.join(unknown)})" if unknown else "")
                + "; compare the versions' run {bench: true} times.")
    else:
        warn = (f"can't tell if it compares with {pid}, the previous ktime of this kernel: "
                f"one of the two does not record {', '.join(unknown)}; compare the "
                "versions' run {bench: true} times.")
    return {"previous_ktime": rec, "warn": warn}


def apply_lifetime_note(summary: dict, got: dict) -> None:
    """Say in ``summary.key_metrics`` whether the capture's warp-lifetime median compares with the
    previous stored ktime of the same kernel (``got``: :func:`lifetime_note_of`)."""
    km = summary.get("key_metrics")
    if not isinstance(km, dict) or "kernel_cycles_median" not in km or not got:
        return
    km["previous_ktime"] = got["previous_ktime"]
    if got.get("warn"):
        km["kernel_cycles_note"] = got["warn"] + " " + LIFETIME_NOTE
        summary.setdefault("caveats", []).insert(0, got["warn"])


def lifetime_note_of(rows: list, run_id: Optional[str], mine: dict) -> dict:
    """``run_id`` against the previous stored ktime in ``rows`` (newest first), or {} for none.

    ``mine`` is this run's facts shaped as its stored row. A fact either row does not record fails
    closed: ``comparable`` is None.
    """
    ids = [r.get("id") for r in rows]
    older = rows[ids.index(run_id) + 1:] if run_id in ids else rows
    prev = next(iter(older), None)
    return _lifetime_note(prev, mine) if prev is not None else {}


# agents read line 111 against the 109 sass_provenance showed, and an LDGSTS as "tma"
EVIDENCE_NOTE = ("producer_line: your source's line, the one sass_provenance shows (a capture "
                 "the serve cannot place there has none), in producer_file. A row inlined from "
                 "a CUDA header takes the line that calls it, and producer_inlined_from names "
                 "the header's line; with no such line of yours, producer_file is the header. "
                 "producer_class tma: any async copy, LDGSTS too.")


def lens_summary(doc: dict) -> dict:
    """The agent-facing lens {headline, key_metrics, evidence, caveats} over a ktime@1 document.  Pure.

    Key and caveat order is the reply's: each phase appends in turn, and the last caveats that
    qualify the headline go first (insert(0)).
    """
    s = doc.get("summary") or {}
    km, cov = _key_metrics(doc, s)
    evidence = _evidence(doc, s)
    caveats = _run_caveats(doc, s, km)
    if s.get("selection"):
        _selection_notes(s, km, caveats, evidence)
    marks = _block_and_mark_metrics(s, km, caveats)
    ad = doc.get("anchor_drift")
    if isinstance(ad, dict) and any(ad.get(k) is not None for k in ("ok", "residual")):
        km["anchor_drift"] = {"ok": ad.get("ok"), "residual": ad.get("residual"),
                              "tolerance": ad.get("residual_tolerance"),
                              "testable": ad.get("testable")}
    codes = collections.Counter(w["code"] for w in doc.get("warnings_coded") or []
                                if isinstance(w, dict) and isinstance(w.get("code"), str)
                                and w["code"])
    if codes:
        km["warning_codes"] = dict(codes)
    from . import ktime_digest as _digest
    if marks:
        from . import ktime_db as _kdb
        if _kdb.has_edges(doc):
            ev = _digest.edges_view(doc)
            if ev and ev.get("hint"):
                km["dependency_hint"] = ev["hint"]
    # every median is over the timed warps only (a hang's headline names its warps' states)
    out = {"headline": _headline(doc, s, km, caveats)
           + ("" if doc.get("capture_mode") == "hang" else coverage_suffix(cov)),
           "key_metrics": km, "evidence": evidence, "caveats": caveats}
    if any(ev.get("producer_line") or ev.get("producer_class") for ev in evidence):
        out["evidence_note"] = EVIDENCE_NOTE
    if doc.get("selection"):
        out["selection"] = doc["selection"]      # what the caller asked for, to repeat the run
    return out


def _key_metrics(doc: dict, s: dict):
    """``(key_metrics, coverage)``: counts, overhead, exit block, lifetime and warp coverage."""
    ov = doc.get("overhead") or {}
    # One count of fired / measured / timed, the run record's. Entry, exit and region markers never
    # measure a wait, so planned and measured must both show ("9 planned, 2 measured").
    from .ktime import report as _kreport
    counts = _kreport.counts_of(doc) or _kreport.run_counts(s.get("per_point") or [])
    km = {**{k: counts[k] for k in _kreport.COUNT_KEYS if k in counts},
          "warps": len(doc.get("warps") or []),
          "shards": len(doc.get("shards") or []),
          "points_free": ov.get("points_free"),
          "points_paid": ov.get("points_paid"),
          "inserted_rows": ov.get("inserted_rows"),
          # measured against the duration shard (entry stamp and exit epilogue only); the ratio
          # is the worst shard's
          "overhead": s.get("overhead_text"),
          "overhead_ratio": ov.get("measured_ratio"),
          "overhead_added_cycles_med": (
              (ov.get("measured") or {}).get("added_cycles_med"))}
    if ov.get("measured_with_exit_ratio") is not None:
        km["overhead_with_exit_ratio"] = ov.get("measured_with_exit_ratio")
        km["overhead_with_exit_added_cycles_med"] = (
            (ov.get("measured") or {}).get("with_exit_added_cycles_med"))
    xb_settle = _kreport.exit_block_settle_text(ov, doc.get("settle_source"))
    if xb_settle:
        km["exit_block"] = xb_settle
    planned = (doc.get("instrumentation_plan") or {}).get("coverage")
    if isinstance(planned, dict) and planned.get("not_timed"):
        km["not_timed"] = planned
    tc = s.get("total_cycles")
    if isinstance(tc, dict) and tc.get("med") is not None:
        km["kernel_cycles_median"] = tc["med"]
        km["kernel_cycles_note"] = LIFETIME_NOTE
    km["coverage"] = cov = warp_coverage(doc)
    return km, cov


def _evidence(doc: dict, s: dict) -> list:
    """The top waits, each with its producer; a newer ranking carries the max beside the median,
    an older document has it per point."""
    per_by_id = {r.get("id"): r for r in s.get("per_point") or [] if isinstance(r, dict)}
    points_by_id = {p.get("id"): p for p in (doc.get("points") or []) if isinstance(p, dict)}
    evidence = []
    for t in (s.get("top_waits") or [])[:8]:
        pid = t.get("point", t.get("id"))
        wc = (per_by_id.get(pid) or {}).get("wait_cycles") or {}
        ev = {"point": pid,
              "median_cycles": t.get("median", t.get("med")),
              "max_cycles": t.get("max", wc.get("max")),
              "share": t.get("share"), "warps": t.get("warps"),
              "wait_scope": t.get("wait_scope"),
              "kind": t.get("kind") or (points_by_id.get(pid) or {}).get("kind"),
              "waiter": t.get("waiter"),
              "producer": t.get("producer"),
              "producer_pc": t.get("producer_pc"),
              "producer_line": t.get("producer_line"),
              **{k: t[k] for k in ("producer_file", "producer_inlined_from")
                 if t.get(k) is not None},
              "producer_class": t.get("producer_class"),
              # the whole loop, not just the firing the home register kept
              "iterations": t.get("iterations")}
        ev.update(_join_producers(t, points_by_id.get(pid)))
        evidence.append(ev)
    return evidence


def _run_caveats(doc: dict, s: dict, km: dict) -> list:
    """What qualifies this run's numbers: warnings, waits that measured none, points that never
    fired, the overhead and how it was measured."""
    from .ktime import report as _kreport
    ov = doc.get("overhead") or {}
    per = s.get("per_point") or []
    # notes naming only points the build left out become one counted line, below
    kept_warnings, dropped_warnings = _kreport.split_warnings(doc)
    caveats = list(kept_warnings)
    # a hang capture re-read under today's rules: what changed qualifies the headline, so first
    hang_reread = (doc.get("hang") or {}).get("reread") if isinstance(
        doc.get("hang"), dict) else None
    if hang_reread:
        caveats.insert(0, hang_reread)
    # A planned wait that measured none, with the planner's demotion note. Only a wait can
    # measure no wait: blocks, brackets, marks and regions carry notes of their own.
    by_id = {p.get("id"): p for p in (doc.get("points") or [])}
    for r in per:
        p = by_id.get(r.get("id")) or {}
        if not r.get("wait_cycles") and p.get("note") \
                and (p.get("kind") or r.get("kind")) in _WAIT_KINDS:
            caveats.append(f"point {r.get('id')} ({p.get('label') or p.get('kind')}"
                           f" at {p.get('pc')}) measured no wait: {p['note']}")
    unfired, unread = _kreport.point_states(doc)
    if unfired:
        caveats.append(f"{len(unfired)} point(s) never fired on any warp "
                       f"(ids {unfired[:8]}): a branch never taken, or a "
                       "sentinel-init point on a path no warp reached")
    if unread:
        # no kept firing is not "never fired"
        caveats.append(f"{len(unread)} logged point(s) kept no firing but may have fired "
                       f"(ids {unread[:8]}): a warp's direct log overflowed, or the "
                       "decoder named an entry of theirs or of no point "
                       "(warps[].log.samples)")
    if len(per) > _MAX_TABLE_POINTS:
        caveats.append(f"the per-point table, the Timeline and ktime_query list the first "
                       f"{_MAX_TABLE_POINTS} of the {len(per)} planned points; the counts are "
                       f"over all {len(per)}")
    note = _kreport.dropped_note(dropped_warnings)
    if note:
        caveats.append(note)
    ratio = ov.get("measured_ratio")
    if ratio is not None and doc.get("capture_mode") == "probe":
        # the probe's ratio is measured against the original cubin, but does not bound one warp's
        # own slowdown (seen: x1.14 whole, +35 % on the median warp)
        caveats.insert(0,
            f"probe build x{ratio:.2f} vs the original cubin: whole-kernel event time, "
            "measured. It does not bound one warp's slowdown, which can be larger")
    elif ratio is not None:
        we_ratio = ov.get("measured_with_exit_ratio")
        we_add = (ov.get("measured") or {}).get("with_exit_added_cycles_med")
        unsettled = not _kreport.settle_text(ov, doc.get("settle_source"))
        if we_ratio is not None and unsettled and ratio <= 1.05 < we_ratio:
            delta = f" ({we_add:+d} cy)" if isinstance(we_add, int) else ""
            caveats.insert(0,
                f"In-body overhead is x{ratio:.2f}. The measured span "
                f"including the exit store block is x{we_ratio:.2f}{delta} "
                "vs the duration control's body-only span")
        caveats.insert(0,
            f"Detailed capture / duration control x{ratio:.2f} at the selected "
            "register declaration; total runtime perturbation from the "
            "original kernel is unmeasured")
    if ov.get("points_paid"):
        caveats.append(f"planner predicts {ov['points_paid']} capture(s) cost issue slots "
                       f"(+1..+13 cy each); {ov.get('points_free', 0)} were "
                       "placed in an existing stall shadow")
    ip_req = (doc.get("instrumentation_plan") or {}).get("request")
    if isinstance(ip_req, dict) and ip_req.get("duration") is False \
            and (doc.get("capture_mode") or "detailed") == "detailed":
        # no overhead control was built (quick implies it): say the overhead is modelled
        note = (("quick" if (s.get("selection") or {}).get("quick") else "duration_shard: false")
                + " built no overhead control, so the overhead is modelled, not "
                  "measured; duration_shard: true builds it (one more full build)")
        add, life = ov.get("added_cycles"), s.get("total_cycles_med")
        if isinstance(add, int) and life:
            # the estimate is the stamps' issue slots; the exit block's stores can cost
            # far more (a tiled transpose ran 358 us instrumented against 220 us)
            cost = (ov.get("exit_block_cost") or {}).get("med")
            note += (f". The model's estimate is {add:+d} cy summed over its stamps "
                     f"({100 * add / life:.1f}% of the median warp), without the exit block"
                     + (f", which measured {cost} cy a warp (median)"
                        if isinstance(cost, (int, float)) else "'s stores"))
        caveats.append(note)
        if not km.get("overhead"):
            km["overhead"] = "not measured: " + note
    return caveats


def _selection_notes(s: dict, km: dict, caveats: list, evidence: list) -> None:
    """What the point and warp selection kept, left out and could not time."""
    sel_out = s["selection"]
    km["quick"] = bool(sel_out.get("quick"))
    unmatched = sel_out.get("classes_unmatched") or []
    if unmatched:
        # a class this kernel has no point of is a note, not a refusal
        caveats.append(
            f"points.classes named {', '.join(unmatched)}: no point of "
            "this kernel is in "
            + ("that class" if len(unmatched) == 1 else "those classes")
            + " (present: "
            + (", ".join(sel_out.get("classes_present") or []) or "none")
            + ")")
    secs = sel_out.get("sections") or []
    if secs:
        skipped = [r for r in (sel_out.get("skipped") or [])
                   if "outside every section" in str(r.get("why", ""))]
        # a section counts the points discovery found in it, so the points the plan then left
        # out (the budget, or leaving points out to keep every warp) are not timed
        omitted = [r.get("row") for r in (sel_out.get("left_out") or [])
                   if isinstance(r, dict) and r.get("kind") not in ("entry", "exit")
                   and isinstance(r.get("row"), int)]
        timed = sum(int(x.get('points') or 0) for x in secs) - sum(
            1 for row in omitted
            if any(isinstance(x.get("first_row"), int) and isinstance(x.get("last_row"), int)
                   and x["first_row"] <= row <= x["last_row"] for x in secs))
        caveats.append(
            f"profiled sections only: {', '.join(x.get('rows', '?') for x in secs)}"
            f" ({timed} point(s) timed); "
            f"{len(skipped)} point(s) outside them not timed; rows outside "
            f"every section: {sel_out.get('sections_outside') or 'none'}")
    wf = sel_out.get("warps") or {}
    if wf:
        km["warps_total"] = wf.get("total")
        km["warps_excluded_by_filter"] = wf.get("excluded_by_filter")
        km["warps_mode"] = wf.get("mode")
        caveats.append(
            f"a warp filter kept {wf.get('captured')} of "
            f"{wf.get('total')} warps: the medians are over those")
        gc = wf.get("group_counts") or {}
        if gc:
            km["warps_early"] = gc.get("early")
            km["warps_late"] = gc.get("late")
            tb = wf.get("time_base") or {}
            unit = wf.get("unit") or "warp"

            def n_units(tag):
                side = wf.get(tag) or {}
                return (len(side.get("ctas") or []) if unit == "cta" else gc.get(tag) or 0)
            caveats.append(
                f"warp groups: {n_units('early')} early and "
                f"{n_units('late')} late {unit}s by "
                f"{wf.get('by')} order"
                + (" per SM" if wf.get("per_sm") else " grid-wide")
                + f", ordered on {tb.get('kind', '?')}"
                + (f" with the {tb.get('source')} {tb.get('ghz')} GHz "
                   f"clock" if tb.get("ghz") is not None else "")
                + (f" (observed {tb['ghz_observed']} GHz over "
                   f"{tb.get('pairs')} same-SM pairs)"
                   if tb.get("ghz_observed") else ""))
            for ev, t in zip(evidence, s.get("top_waits") or []):
                if t.get("groups"):
                    ev["groups"] = t["groups"]
        caveats.extend(wf.get("notes") or ())
    left = sel_out.get("left_out") or []
    if left:
        km["points_left_out"] = len(left)
        caveats.append(
            f"{len(left)} point(s) were left out of this build: "
            + ", ".join(f"{r.get('pc')} ({r.get('why')})"
                        for r in left[:4]))
    for r in sel_out.get("forced") or []:
        if not r.get("timed"):
            # the pid too: a bracket can share the forced wait's pc
            pid = f", pid {r['pid']}" if r.get("pid") is not None else ""
            at = row_ref(r["row"]) if isinstance(r.get("row"), int) else "row unknown"
            caveats.append(f"FORCED point {r.get('pc')} ({at}{pid}) was not timed: {r.get('why')}")
    skipped = sel_out.get("skipped") or []
    if skipped:
        caveats.append(
            f"{len(skipped)} point(s) were left out by request: "
            + ", ".join(str(r.get("pc")) for r in skipped[:6]))


def _block_and_mark_metrics(s: dict, km: dict, caveats: list) -> list:
    """SASS blocks and source marks as metrics, with a caveat for each one not timed; -> the marks."""
    blocks = s.get("sass_blocks") or []
    if blocks:
        km["sass_blocks"] = [
            {"label": b.get("label"), "lines": b.get("lines"),
             **({k: (b.get("cycles") or {}).get(k)
                 for k in ("med", "min", "max", "n")} if b.get("cycles")
                else {"counted": True} if b.get("counted")
                else {"why": b.get("why")})}
            for b in blocks]
        caveats.extend(f"SASS {b.get('label')} was not timed: {b.get('why')}"
                       for b in blocks if not b.get("cycles") and not b.get("counted"))
    marks = [m for m in s.get("marks") or [] if isinstance(m, dict) and m.get("name")]
    if marks:
        km["marks"] = []
        for m in marks:
            kind = "bracket" if m.get("kind") == "bracket" else "mark"
            v = m.get("cycles" if kind == "bracket" else "arrival")
            if isinstance(v, dict) and isinstance(v.get("med"), (int, float)) \
                    and not isinstance(v.get("med"), bool):
                km["marks"].append({"name": m["name"], "kind": kind, "med": v["med"],
                                    "n": v.get("n")})
            elif m.get("counted"):
                # capture_mode counters: counted, its sums and counts are in counters.points
                km["marks"].append({"name": m["name"], "kind": kind, "counted": True})
            else:
                why = m.get("why") or "not timed"
                km["marks"].append({"name": m["name"], "kind": kind, "why": why})
                if not any(str(m["name"]) in c and "not timed" in c for c in caveats):
                    caveats.append(f"{kind} '{m['name']}' was not timed: {why}")
        ivs = [iv for iv in s.get("mark_intervals") or [] if isinstance(iv, dict)]
        if ivs:
            km["mark_intervals"] = [{"from": iv.get("from"), "to": iv.get("to"),
                                     "med": (iv.get("cycles") or {}).get("med"),
                                     "n": iv.get("n")} for iv in ivs]
    return marks


def _headline(doc: dict, s: dict, km: dict, caveats: list) -> str:
    """The engine's headline with the board, the loop and register-wall words and the overflow fix."""
    from . import ktime_digest as _digest
    from .ktime import report as _kreport
    head = s.get("headline") or "no ktime summary"
    gi = _digest.gpu_identity(doc)
    if gi:
        # the board right after the engine's own words: a reader may cut the later warnings
        head += f" [{gi['tag']}]"
        km["gpu"] = gi
    if doc.get("capture_mode") != "hang":
        # A newer capture carries the loops "last" warning in summary.loop_uncaptured and its
        # headline; an older one no reader normalized is derived here by the same rule.
        lu = s.get("loop_uncaptured")
        derived = not isinstance(lu, dict) or bool(lu.get("derived"))
        if not isinstance(lu, dict):
            lu = _digest.loop_uncaptured_view(doc)
        if derived and lu and lu.get("warn") and lu.get("text"):
            head += " — " + lu["text"]
        if lu:
            km["loop_uncaptured"] = {k: lu.get(k) for k in ("share", "pct", "mode", "warn",
                                                             "points", "threshold", "text")}
        # the big regions the plan selected and did not measure: the first caveat
        uv = _digest.unmeasured_view(doc)
        if uv and uv.get("text"):
            km["unmeasured"] = {"waits": uv["waits"], "selected": uv["selected"],
                                "why": uv["why"], "regions": uv["named"],
                                "rowless": uv.get("rowless", 0),
                                "more_regions": len(uv["regions"]) - len(uv["named"]),
                                "text": uv["text"]}
            caveats.insert(0, uv["text"])
        # most selected waits found no register home: said before everything else
        rw = s.get("register_wall")
        if not isinstance(rw, dict):
            rw = _digest.register_wall_view(doc)
        if rw and rw.get("text"):
            km["register_wall"] = {k: rw.get(k) for k in ("selected", "walled", "measured",
                                                          "why", "quick_only", "direct",
                                                          "probe", "text")}
            caveats.insert(0, rw["text"])
    fix = _kreport.overflow_fix(doc)
    if fix:
        km["overflow_fix"] = fix
        head += " — " + fix["text"]
    # D19: a direct capture with spill: true names its spilled sites
    sp = ((doc.get("instrumentation_plan") or {}).get("direct") or {}).get("spill")
    if isinstance(sp, dict):
        km["spill"] = {k: sp.get(k) for k in ("sites", "registers", "slots", "bytes",
                                               "frame_before", "frame_after")}
        if sp.get("sites"):
            from .ktime.driver import spill_note
            head += " — " + spill_note(sp)
    return head


def settle_source_of(body: dict, persistent: bool) -> Optional[str]:
    """What set a capture's exit-block settle: ``settle_ns``, else ``persistent``'s default, else None."""
    if body.get("settle_ns") is not None:
        return "settle_ns"
    return "persistent" if persistent else None


def note_register_wall(doc: dict) -> None:
    """Write ``summary.register_wall`` into a fresh capture when its register plan found no home
    for most selected waits.

    The probe clause is read here once (a status call at most, never a dispatch), so a later
    hermetic ktime_get says what the run said. It is left out where probe mode is known not to
    serve the request, and where its source keeps __sass__ blocks, since its words cannot name
    the need the serve could not check (preflight.probe_known).
    """
    from . import ktime_digest as _digest
    if _digest.register_wall_view(doc) is None:
        return
    from .ktime import preflight as _kpre
    yes = (not _kpre.is_probe_ruled_out() and not _kpre.probe_keeps_blocks()
           and _kpre.probe_capability()[0] == _kpre.PROBE_YES)
    doc.setdefault("summary", {})["register_wall"] = _digest.register_wall_view(doc, probe_yes=yes)


def with_lens_warning(payload: dict) -> dict:
    """``payload`` with the lens's register-wall text as its top-level ``warning``, ahead of its
    own, and the output gate's verdict on outputs it left unchecked as its top-level
    ``outputs_warning``, right after the warning. A cut reply keeps both at any cap
    (mcp_pages._with_own_warning), each within its own length, so neither the wall nor a default
    launch's line can push the verdict off the first page, nor the verdict cut either of them.
    A run whose kernel changed or whose build is unverified leads with ``schedule_label``
    (:func:`_schedule_reply`); a run on your kernel keeps its reply as it was."""
    from .ktime.output_gate import outputs_line
    s = payload.get("summary") if isinstance(payload, dict) else None
    s = s if isinstance(s, dict) else {}
    km = s.get("key_metrics") if isinstance(s.get("key_metrics"), dict) else {}
    rw = km.get("register_wall") if isinstance(km.get("register_wall"), dict) else {}
    wall, verdict = rw.get("text"), outputs_line(s.get("caveats"))
    sched = _schedule_reply(payload.get("ktime") if isinstance(payload, dict) else None)
    if not wall and not verdict and not sched:
        return payload
    out = dict(payload)
    if wall:
        had = payload.get("warning")
        out["warning"] = wall + (f" Also: {had}" if isinstance(had, str) and had else "")
    if verdict:
        # where a whole reply is read first: right after ok, stage and the warning
        head = {k: out[k] for k in ("ok", "stage", "warning") if k in out}
        out = {**head, "outputs_warning": verdict,
               **{k: v for k, v in out.items() if k not in head and k != "outputs_warning"}}
    if sched:
        # the label leads the whole reply, ahead of ok, so no reader meets a number first;
        # the summary follows the head (ok, stage and the warnings)
        head = {k: out[k] for k in ("ok", "stage", "warning", "outputs_warning") if k in out}
        out = {"schedule_label": sched["schedule_label"], **head, "schedule": sched["schedule"],
               **{k: v for k, v in out.items() if k not in head and k not in sched}}
    return out


def _schedule_reply(doc) -> dict:
    """A run's ``schedule`` outcome (ktime/schedule.py) as a reply's top-level keys when its
    kernel changed or its build is unverified: the ``schedule_label``, then a short ``schedule``
    summary. {} for a run on your kernel (label None), whose reply stays the one it was before
    the key, and for a document without the block."""
    label = schedule_label(doc)
    if label is None:
        return {}
    block = doc["schedule"]
    n_rows, n_pairs, n_forced_rows = schedule_counts(block)
    return {"schedule_label": label,
            "schedule": {"used": block.get("used"), "verified": block.get("verified"),
                         "kernel_changed": block.get("kernel_changed"),
                         "changed_rows": n_rows, "forced_pairs": n_pairs,
                         "forced_rows": n_forced_rows}}


def _schedule_keys(block) -> tuple:
    """``(the changed rows' pcs, the forced pairs' (producer pc, consumer pc), the forced single
    rows' pcs)`` of a ``schedule`` block, each once: every shard lists the rows it changed and the
    pairs it forced, and a pair may have one record per register, so a row is its pc and a pair its
    two rows, as the label counts them (schedule.label_text). A forced record of one row
    names its row as both pcs, so it is a forced row, not a pair."""
    block = block if isinstance(block, dict) else {}
    rows = {r.get("pc") for r in block.get("changed_rows") or () if isinstance(r, dict)}
    forced = {(p.get("producer_pc"), p.get("consumer_pc"))
              for p in block.get("forced_pairs") or () if isinstance(p, dict)}
    return rows, {k for k in forced if k[0] != k[1]}, {k[0] for k in forced if k[0] == k[1]}


def schedule_counts(block) -> tuple:
    """``(changed rows, forced pairs, forced rows)`` of a run's ``schedule`` block, each counted
    once (:func:`_schedule_keys`)."""
    return tuple(len(keys) for keys in _schedule_keys(block))


def schedule_digest(block) -> str:
    """16 hex digits of the sha256 of a ``schedule`` block's changed rows, each as (shard, pc, the
    control word ktime wrote into it), and its forced pairs, each as (shard, producer, consumer),
    each once and sorted: two runs built under one schedule value time the same kernel only when
    their digests match (ktime_diff's ``schedule`` fact). Each shard is a kernel of its own, so two
    repairs that wrote other words into one row, or into other shards, differ."""
    block = block if isinstance(block, dict) else {}
    rows = {(r.get("shard"), r.get("pc"), json.dumps(r.get("after"), sort_keys=True))
            for r in block.get("changed_rows") or () if isinstance(r, dict)}
    pairs = {(p.get("shard"), p.get("producer_pc"), p.get("consumer_pc"))
             for p in block.get("forced_pairs") or () if isinstance(p, dict)}
    text = json.dumps({"changed_rows": sorted(rows, key=str), "forced_pairs": sorted(pairs, key=str)})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def schedule_label(doc) -> Optional[str]:
    """The label of a run whose kernel changed or whose build is unverified (ktime/schedule.py,
    the reported case), which every reply and report of the run leads with; None for a run built under proven
    terms with nothing changed, and for a document from before the driver wrote the block."""
    block = doc.get("schedule") if isinstance(doc, dict) else None
    label = block.get("label") if isinstance(block, dict) else None
    return label if isinstance(label, str) and label else None


def with_schedule_label(doc, reply: dict) -> dict:
    """``reply`` with ``doc``'s ``schedule_label`` as its first key, or ``reply`` itself when
    the run has none."""
    label = schedule_label(doc)
    return {"schedule_label": label, **reply} if label else reply

"""ktime report: merged clocks -> the ktime@1 artifact and its summary.
The summary is the agent-facing answer (where do we wait, how long, on whose
scoreboard) beside the full per-warp table: a schema string, a one-sentence headline,
provenance labels, and no number without its denominator.
"""
from __future__ import annotations

import operator
import re
from decimal import ROUND_HALF_UP, Decimal
from itertools import repeat
from typing import TYPE_CHECKING, Optional

import numpy as np

from .model import (BRACKET, MARK, SASS_BLOCK, SCHEMA, SPAN_KINDS, STORAGE_STORE,
                    PlannedPoint, clock_wrap_text, coded_warnings,
                    dedupe_warnings, pre_pid, prod_pid, shape_of)
from .merge import rel
from .report_counts import (  # noqa: F401 - re-exported: report is the public seam
    COUNT_KEYS, WAIT_KINDS, counts_of, counts_text, empty_headline, log_unattributed,
    point_states, run_counts, split_warnings, dropped_note, unfired_ids, unread_ids,
)
from .report_marks import (  # noqa: F401
    LOG_BAD_CLOCKS_WHY, LOG_UNREAD_WHY, MARK_ECHO, mark_columns, mark_raw_keys, mark_stats,
    mark_summary, marks_headline,
)
from .report_stats import (  # noqa: F401
    PAIR_CONST, _const, _median, _stats, block_stats, decode_drained_ring, decode_smem_ring,
    loop_clock_summary, ring_kept_notes, ring_stats, smem_ring_saturated_note, smem_ring_stats,
    smem_ring_wrap_note, wait_stats,
)

if TYPE_CHECKING:
    from . import ringdrain_read


def _drain_image(sr: dict, drain) -> Optional["ringdrain_read.DrainImage"]:
    """The drained ring's two buffers as the run read them back, indexed once; None for a
    ring without the drain. A buffer that did not come back (None) reads as empty, so every wait
    it held counts as lost rather than vanishing, and the lost line names the buffer."""
    dr = sr.get("drain")
    if not dr:
        return None
    from . import ringdrain_read
    from .driver.ringdrain import DrainSizes
    fixed, pool = drain if drain else (None, None)
    return ringdrain_read.read_image(fixed, pool, DrainSizes.from_record(dr["sizes"]))


def _drain_lost(drained: list, img, sr: dict) -> Optional[str]:
    """The lost line (ring_drain_lost), or None when every wait came back. Whether a tail
    may leave a chunk behind comes from the plan's record."""
    from . import ringdrain_read
    dr = sr["drain"]
    return ringdrain_read.drain_lost_note(drained, img,
                                          can_overwrite=bool(dr.get("deferred")
                                                             or dr.get("no_take")))


def _kept_latency(lat: dict) -> dict:
    """A point's ``latency`` from its row's (the smem ring's or the firing log's): the medians
    over the kept firings that carry a total, and the firings whose producer clock read after
    the wait (the log's; the ring keeps none)."""
    return {"total": lat["total"]["med"] if lat["total"] else None,
            "exposed": lat["exposed"]["med"] if lat["exposed"] else None,
            "hidden": lat["hidden"]["med"] if lat["hidden"] else None,
            "n": lat["n"], "scope": lat["scope"],
            "producer_after_wait": lat.get("producer_after_wait", 0)}


def _latency(pp: PlannedPoint, merged: dict, col: list):
    """One point's exposed / total / hidden cycles over the warps. total =
    (post - producer stamp) - total_const, issue to end of wait; hidden = total - exposed.
    None without a producer stamp, a settled constant, or a warp holding both words. A loop
    point's numbers are its last firing's."""
    if pp.home_prod is None or pp.total_const is None:
        return None
    pid = pp.point.pid
    prod = merged["points"].get(prod_pid(pid))
    if not prod or not col:
        return None
    pre = merged["points"].get(pre_pid(pid)) if pp.home_pre is not None \
        else None
    const = _const(pp) if pre is not None else None
    tot_w, exp_w, hid_w = [], [], []
    reordered = 0
    for w, (b, p) in enumerate(zip(col, prod)):
        # A producer stamp after the post: it fired again after the wait's last firing, so no
        # total for that warp (never a wrapped 4-billion-cycle one).
        if b is None or p is None or p > b:
            reordered += (b is not None and p is not None)
            tot_w.append(None)
            exp_w.append(None)
            hid_w.append(None)
            continue
        t = max(0, (b - p) - pp.total_const)
        tot_w.append(t)
        a = pre[w] if (pre is not None and w < len(pre)) else None
        if a is None:
            exp_w.append(None)
            hid_w.append(None)
        else:
            e = max(0, rel(b, a) - const)
            exp_w.append(e)
            hid_w.append(max(0, t - e))
    tots = [t for t in tot_w if t is not None]
    scope = ("last_firing" if (pp.point.loop_header is not None or pp.ring is not None)
             else "whole")
    if not tots:
        if not reordered:
            return None
        # Every warp's producer stamp came after its wait: no total, and the record says why.
        empty = {"total": None, "exposed": None, "hidden": None,
                 "scope": scope, "const": pp.total_const,
                 "producer_after_wait": reordered}
        return {"stats": dict(empty),
                "point": {**empty, "n": 0,
                          "per_warp": {"total": tot_w, "exposed": exp_w,
                                       "hidden": hid_w}}}
    exps = [e for e in exp_w if e is not None]
    hids = [h for h in hid_w if h is not None]
    stats = {"total": wait_stats(tots),
             "exposed": wait_stats(exps) if exps else None,
             "hidden": wait_stats(hids) if hids else None,
             "scope": scope, "const": pp.total_const,
             "producer_after_wait": reordered}
    point = {"total": stats["total"]["med"],
             "exposed": stats["exposed"]["med"] if exps else None,
             "hidden": stats["hidden"]["med"] if hids else None,
             "n": len(tots), "scope": scope,
             "producer_after_wait": reordered,
             "per_warp": {"total": tot_w, "exposed": exp_w, "hidden": hid_w}}
    return {"stats": stats, "point": point}


_NONE_OR_INT = frozenset({int, type(None)})


def _int_column(col, n: int, memo: Optional[dict] = None):
    """``(values, fired)`` int64/bool arrays of ``n`` warps from a merge column (missing warps
    unfired), or None when a value is not a plain int64 (the caller loops instead). ``memo``:
    the conversions already made, by column and ``n`` (assemble reads each column twice)."""
    if memo is not None:
        key = (id(col), n)
        if key not in memo:
            memo[key] = _int_column(col, n)
        return memo[key]
    if col is None:
        return np.zeros(n, np.int64), np.zeros(n, bool)
    col = col[:n]
    types = set(map(type, col))
    if not types <= _NONE_OR_INT:
        return None
    fired = np.zeros(n, bool)
    vals = np.zeros(n, np.int64)
    if types == {int}:
        # every warp fired: one C conversion, no object array
        try:
            vals[:len(col)] = np.array(col, dtype=np.int64)
        except OverflowError:
            return None
        fired[:len(col)] = True
        return vals, fired
    arr = np.array(col, dtype=object)
    if arr.size:
        f = arr != None  # noqa: E711 - elementwise
        try:
            vals[:arr.size][f] = arr[f].astype(np.int64)
        except OverflowError:
            return None
        fired[:arr.size] = f
    return vals, fired


def _clock_grid(cols: list, n: int, memo: Optional[dict] = None):
    """``(clocks rows, fired rows)`` of a relative merge per warp (0/False where unfired), one
    numpy transpose; None when a word is not a plain int."""
    if not cols:
        return [[] for _ in range(n)], [[] for _ in range(n)]
    vals = np.zeros((n, len(cols)), np.int64)
    fired = np.zeros((n, len(cols)), bool)
    for k, col in enumerate(cols):
        got = _int_column(col, n, memo)
        if got is None:
            return None
        vals[:, k], fired[:, k] = got
    return vals.tolist(), fired.tolist()


def _pair_waits(pre: list, col: list, const: int, memo: Optional[dict] = None):
    """``(waits, per_warp)`` of one pair point: max(0, rel(post, pre) - const) for warps where
    both fired, and the same per warp with None. None when a stamp is not a plain int."""
    n = min(len(pre), len(col))
    a = _int_column(pre, n, memo)
    b = _int_column(col, n, memo)
    if a is None or b is None:
        return None
    both = a[1] & b[1]
    w = np.maximum(0, ((b[0] - a[0]) & 0xFFFFFFFF) - int(const))
    waits = w[both].tolist()
    per = w.astype(object)
    per[~both] = None
    return waits, per.tolist()


def block_headline(blocks: list) -> str:
    """The headline of a capture whose answer is its SASS blocks."""
    timed = [b for b in blocks if b.get("cycles")]
    if not timed:
        return "no SASS block was measured"
    def one(b):
        c = b["cycles"]
        lines = b.get("lines")
        at = f" (lines {lines[0]}–{lines[1]})" if lines else ""
        return (f"SASS {b['label']}{at}: median {c['med']} cy, "
                f"min {c['min']}, max {c['max']} over {c['n']} warps")
    head = "; ".join(one(b) for b in timed[:2])
    if len(timed) > 2:
        head += f"; {len(timed) - 2} more block(s)"
    untimed = len(blocks) - len(timed)
    if untimed:
        head += f" ({untimed} block(s) not timed)"
    return head


# Marks and brackets.

# Detailed/duration-control ratios above this belong in the headline.
OVERHEAD_LOUD = 1.25


def _med_i(vals: list) -> int:
    """A whole-cycle median."""
    return int(round(_median(sorted(vals))))


def warp_totals(warps, slot_of_pid, entry_slot, exit_pids):
    """Per warp: entry stamp -> its last exit stamp in cycles, and the exit id taken. On
    one raw ``merge.decode_buffer`` output, wrap-safe against the warp's own entry; None
    without an entry or exit."""
    tot, ex = [], []
    for w in warps:
        cl = w["clocks"]
        e = cl[entry_slot] if entry_slot is not None else 0
        vals = []
        if e:
            for pid in exit_pids:
                slot = slot_of_pid.get(pid)
                if slot is None:
                    continue
                c = cl[slot]
                if c:
                    vals.append(rel(c, e))
        tot.append(max(vals) if vals else None)
        ex.append(w["exit_id"])
    return tot, ex


def measured_overhead(duration: dict, shards: list) -> dict:
    """Incremental cost versus the duration control, in cycles.

    ``duration``: the duration variant's ``warp_totals`` (entry stamp and exit block only);
    ``shards``: one {"shard", "totals", "exits"} per measured shard. A shard is compared only
    on warps that took the same exit id in both launches (two exits are two amounts of work),
    both medians over exactly those. An optional per-warp ``exit_ends`` also
    extends a matched body through its exit block. Only the monotone subset
    contributes to that ratio and its ``with_exit_duration_med`` denominator.

    -> {"duration_total_med", "shards": [{"shard", "total_med", "duration_med", "warps",
    "ratio", "added_cycles_med"}], "worst_ratio", "worst_shard", "added_cycles_med",
    "warnings"}"""
    dur_tot, dur_ex = duration["totals"], duration["exits"]
    have = [t for t in dur_tot if t is not None]
    out: dict = {"duration_total_med": (_med_i(have) if have else None),
                 "shards": [], "worst_ratio": None, "warnings": []}
    if not have:
        if duration.get("captured") and duration.get("matched") == 0:
            reason = ("the duration control captured different warps; use a "
                      "'ctas' range without 'max_warps' or 'smids'")
        else:
            reason = "no usable entry-to-exit duration for the measured warps"
        out["warnings"].append(reason + "; overhead stays modelled, not measured")
        return out
    worst = None
    worst_we = None
    for sh in shards:
        # Keep the control for each measurement alongside its own warp.
        # An absent block stamp must not discard an otherwise valid body.
        body, controls, ends, end_controls = [], [], [], []
        exit_ends = sh.get("exit_ends")
        for i, (a, b, xa, xb) in enumerate(zip(sh["totals"], dur_tot, sh["exits"], dur_ex)):
            if a is None or b is None or not xa or xa < 0 or xa != xb:
                continue
            body.append(a)
            controls.append(b)
            if exit_ends is not None and i < len(exit_ends):
                end = exit_ends[i]
                if end is not None and end >= a:
                    ends.append(end)
                    end_controls.append(b)
        rec = {"shard": sh["shard"], "warps": len(body),
               "total_med": None, "duration_med": None,
               "ratio": None, "added_cycles_med": None}
        if body:
            a_med, b_med = _med_i(body), _med_i(controls)
            rec["total_med"] = a_med
            rec["duration_med"] = b_med
            rec["added_cycles_med"] = a_med - b_med
            if b_med:
                rec["ratio"] = round(a_med / b_med, 4)
        if exit_ends is not None:
            rec["with_exit_warps"] = len(ends)
        if ends:
            we_med = _med_i(ends)
            we_dur_med = (rec["duration_med"] if len(ends) == len(body)
                          else _med_i(end_controls))
            rec["with_exit_med"] = we_med
            rec["with_exit_duration_med"] = we_dur_med
            rec["with_exit_added_cycles_med"] = we_med - we_dur_med
            rec["with_exit_ratio"] = round(we_med / we_dur_med, 4) if we_dur_med else None
            if we_dur_med and (worst_we is None
                               or rec["with_exit_ratio"] > worst_we["with_exit_ratio"]):
                worst_we = rec
        out["shards"].append(rec)
        if rec["ratio"] is not None and (worst is None
                                         or rec["ratio"] > worst["ratio"]):
            worst = rec
    if worst is not None:
        out["worst_ratio"] = worst["ratio"]
        out["worst_shard"] = worst["shard"]
        out["added_cycles_med"] = worst["added_cycles_med"]
    if worst_we is not None:
        out["worst_with_exit_ratio"] = worst_we["with_exit_ratio"]
        out["worst_with_exit_shard"] = worst_we["shard"]
        out["with_exit_added_cycles_med"] = worst_we["with_exit_added_cycles_med"]
    slow = [r["shard"] for r in out["shards"]
            if r["ratio"] is not None and r["ratio"] < 1]
    if slow:
        out["warnings"].append(
            "duration control slower than detailed shard(s) "
            + ", ".join(str(x) for x in slow)
            + "; this does not establish a speedup over the original kernel")
    if not [r for r in out["shards"] if r["warps"]]:
        out["warnings"].append(
            "no warp took the same exit in a measured shard and in the "
            "duration shard, so overhead stays modelled, not measured")
    return out


def overhead_text(measured: dict, overhead: dict | None = None):
    """The one-line detailed vs duration-control comparison, or None. ``overhead`` adds the exit
    block's row count when the ledger has it."""
    if not measured:
        return None
    r = measured.get("worst_ratio")
    add = measured.get("added_cycles_med")
    if r is None or add is None:
        return None
    we_r = measured.get("worst_with_exit_ratio")
    we_add = measured.get("with_exit_added_cycles_med")
    if we_r is not None and we_add is not None:
        ws = measured.get("worst_shard")
        we_s = measured.get("worst_with_exit_shard")
        sh_note = (f"worst shard {ws}" if we_s is None or we_s == ws
                   else f"worst shard {ws} in-body, shard {we_s} with exit")
        text = (f"overhead x{r:.2f} ({add:+d} cy) in-body, "
                f"x{we_r:.2f} ({we_add:+d} cy) with exit block ({sh_note})")
    else:
        text = (f"overhead x{r:.2f} ({add:+d} cy) worst shard "
                f"{measured.get('worst_shard')}")
    n = (overhead or {}).get("exit_block_rows")
    if n:
        text += f"; exit block {n} rows"
    cost = (overhead or {}).get("exit_block_cost")
    if cost and cost.get("med") is not None:
        text += f", {cost['med']} cy measured (median, block_end - block_start)"
    settle = settle_text(overhead)
    if settle:
        text += f": {settle}"
    return text


def _cycles_words(n) -> str:
    """``2.30 M cycles`` / ``41.2 k cycles`` / ``870 cycles``."""
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.2f} M cycles"
    if n >= 1e4:
        return f"{n / 1e3:.1f} k cycles"
    return f"{n:g} cycles"


# What set the settle (a run record's ``settle_source``).
SETTLE_SOURCES = {"persistent": "persistent: true's default",
                  "settle_ns": "the request's settle_ns"}


def settle_text(overhead, source=None) -> Optional[str]:
    """The exit block's NANOSLEEP settle from the run record, in words ("the settle
    before its stores, 1 ms in 5 NANOSLEEPs (persistent: true's default)"). ``source`` names
    what set it when known. None without a settle or for a record predating the keys."""
    ov = overhead if isinstance(overhead, dict) else {}
    ns, k = ov.get("exit_block_settle_ns"), ov.get("exit_block_nanosleeps")
    if isinstance(ns, bool) or not isinstance(ns, (int, float)) or ns <= 0:
        return None
    t = f"{ns / 1e6:g} ms" if ns >= 1e6 else f"{ns / 1e3:g} us"
    n = (f" in {k} NANOSLEEP{'' if k == 1 else 's'}"
         if isinstance(k, int) and not isinstance(k, bool) and k > 0 else "")
    why = SETTLE_SOURCES.get(source) if isinstance(source, str) else None
    return f"the settle before its stores, {t}{n}" + (f" ({why})" if why else "")


def exit_block_settle_text(overhead, source=None) -> Optional[str]:
    """The exit block's measured slice beside its settle, or None without a settle."""
    settle = settle_text(overhead, source)
    if not settle:
        return None
    cost = (overhead or {}).get("exit_block_cost")
    med = cost.get("med") if isinstance(cost, dict) else None
    head = (f"exit block {_cycles_words(med)} (median)" if isinstance(med, (int, float))
            and not isinstance(med, bool) else "exit block")
    return f"{head}: {settle}"


def point_json(pp: PlannedPoint, texts, pcs) -> dict:
    pt = pp.point
    out = {
        "id": pt.pid, "kind": pt.kind, "row": pt.row, "pc": pt.pc,
        # The measuring shard's shape, which the point takes too.
        "shape": shape_of(pp), "wait_bits": list(pt.wait_bits),
        # What the point waits on; empty for entry and exit.
        "classes": list(pt.classes),
        "producers": [{"pc": pr.pc, "row": pr.row, "text": pr.text,
                       "barrier": pr.barrier, "line": pr.line,
                       "class": pr.lat_class,
                       "write_completion": pr.write_completion} for pr in pt.producers],
        # "immediate" rings every firing, "last" only the final firing.
        "loop": ("ring" if pp.smem_ring is not None
                 else "immediate" if pp.ring is not None
                 else "last" if pt.loop_header is not None else None),
        # The mode the planner could afford for this point.
        "loop_mode": ("ring" if pp.smem_ring is not None
                      else "immediate" if pp.ring is not None
                      else "last" if pt.loop_header is not None else None),
        # This point's place in its smem ring batch.
        "smem_ring": pp.smem_ring,
        "lane_varying": pt.lane_varying,
        # Init comes from the homes (the planner placed or skipped it), never from
        # Point.dominates_exit; a ladder zero reads the same.
        "init": ("sentinel" if any(
            h is not None and h.init in ("sentinel", "ladder")
            for h in (pp.home_pre, pp.home)) else "none"),
        # An exit stamp is stored by the shared exit block: it owns no register.
        "storage": (("store" if pp.home.storage == "store"
                     else (pp.home.regs_final() or ("block",))[0])
                    if pp.home else None),
        # CS2UR straight into the UR, or CS2R into an R.
        "capture": ("cs2ur" if pp.home is not None and pp.home.direct
                    else "cs2r") if pp.home else None,
        "perturbation": pp.perturbation, "shard": pp.shard,
        "anchor": pt.anchor, "note": pt.note,
        # The waiter's own SASS text: a row index alone cannot name it.
        "text": _row_text(pt, texts),
        # A pair point owns two clock words.
        "pair": (["pre", "post"] if pp.home_pre is not None else None),
        "wait_const": (_const(pp) if pp.home_pre is not None else None),
        "label": _label(pt, texts),
    }
    if pp.home is not None and pp.home.storage == "store":
        # How this point's stamps were stored.
        from .direct import record as _direct_record
        out["direct"] = _direct_record(pp)
    if pt.forced:
        # Named by the caller, so no ranking or capacity rule dropped it.
        out["forced"] = True
    if pt.pinned:
        # A point named by row (anchors.pcs, a block, a mark or bracket).
        out["pinned"] = True
    if pt.marks:
        out["marks"] = list(pt.marks)
    if getattr(pt, "mark_host", False):
        # A wait kept only for the mark on it: no headline leads with it.
        out["mark_host"] = True
    if getattr(pt, "selected_by", None):
        # The pattern and producer through which points.opcodes selected it.
        out["selected_by"] = pt.selected_by
    if pt.bracket:
        out["bracket"] = dict(pt.bracket)
        out["span"] = list(pt.span) if pt.span else None
    if pt.kind == SASS_BLOCK and pt.sass_block:
        # The block's label, lines and rows, nameable without the summary.
        out["sass_block"] = dict(pt.sass_block)
        out["span"] = list(pt.span) if pt.span else None
    in_ring = pp.smem_ring is not None
    prow = (getattr(pt, "producer_ring_row", None) if in_ring
            else pt.producer_row)
    if prow is not None:
        # The row the producer stamp follows (``slot`` added by ``assemble``). ``const``
        # None: total not measured (the note says why); ``shared``: a neighbour's word;
        # ``evidence``: producer in another block; a ring stamp may follow a loop-carried arm.
        out["producer_stamp"] = {
            "row": prow, "pc": (pcs[prow] if pcs and prow < len(pcs) else None),
            "text": (str(texts[prow]) if texts and prow < len(texts) else ""),
            "planned": pp.home_prod is not None,
            "shared": bool(pp.prod_shared),
            "evidence": bool(pt.producer_evidence),
            "const": pp.total_const,
            **({"ring": True, "loop_carried": prow > pt.row} if in_ring else {})}
    if pp.pre_shared or pp.stamp_shared:
        # The shared capture: which stamps ride a neighbour's CS2R.
        out["shared_stamps"] = ((["pre"] if pp.pre_shared else [])
                                + (["post" if pp.home_pre is not None
                                    else "stamp"] if pp.stamp_shared else []))
    return out


def _label(pt, texts) -> str:
    """The short name the strip shows: kind + the waited row's root."""
    if pt.kind == "bar" and pt.shape == "single" and "post-only" in (pt.note or ""):
        return "BAR post-only timestamp (no wait duration)"
    if pt.kind == SASS_BLOCK:
        blk = pt.sass_block or {}
        lines = blk.get("lines")
        return (f"SASS {blk.get('label') or 'block'}"
                + (f" (lines {lines[0]}–{lines[1]})" if lines else ""))
    if pt.kind in (MARK, BRACKET) and pt.label:
        return pt.label
    root = opcode_of(_row_text(pt, texts)).split(".")[0]
    return f"{pt.kind} {root}".strip() if root else pt.kind


def _row_text(pt, texts) -> str:
    """The SASS text of a point's own row, or ""."""
    try:
        if texts and 0 <= pt.row < len(texts):
            return str(texts[pt.row] or "")
    except Exception:  # noqa: BLE001 - a name is decoration
        pass
    return ""


def opcode_of(text) -> str:
    """The opcode of one row, predicate skipped, modifiers kept (``LDG.E.CONSTANT``)."""
    parts = str(text or "").split()
    if not parts:
        return ""
    op = parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]
    return op.rstrip(",;")


def wait_name(waiter_text, waiter_pc, prod_text, prod_pc, *,
              kind=None, producer_count=1) -> str:
    """One naming for a wait on every surface: "wait at STS (0x160) for
    LDG.E.CONSTANT (0x50)". ktimeline.js writes the same sentence."""
    if kind == "sb_wait" and producer_count > 1:
        return (f"scoreboard join at {waiter_pc or 'an unnamed row'} "
                f"({producer_count} candidate producers)")
    s = "wait at " + (opcode_of(waiter_text) or "an unnamed row")
    if waiter_pc:
        s += f" ({waiter_pc})"
    if prod_text or prod_pc:
        s += " for " + (opcode_of(prod_text) or "an unattributed producer")
        if prod_pc:
            s += f" ({prod_pc})"
    return s


# ktimeline.js ZERO_CY: a wait of at most this many cycles reads as ~0.
ZERO_CY = 2


def pct_text(share) -> str:
    """A share as the UI prints it, digit for digit (ktimeline.js fmtPct). toFixed rounds the
    exact double half up where Python rounds half to even (0.25 gave "0.3%" vs "0.2%"), so
    round as toFixed does; negative zero prints "0.0"."""
    v = Decimal(float(share) * 100)
    if v == 0:
        return "0.0%"
    return f"{v.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def lead_wait(ranked: list, mark_hosts) -> Optional[dict]:
    """The ranked wait a headline may lead with, or None (ktimeline.js leadWait). Never a wait
    kept only for its mark, one of ZERO_CY cycles or fewer, or one whose share prints 0.0%.
    ``ranked``: every measured wait, largest first (not just the summary's eight). With none,
    blocks or marks lead."""
    zero = pct_text(0)
    for t in ranked:
        if t.get("point") in mark_hosts:
            continue
        med = t.get("median")
        if med is None or med <= ZERO_CY:
            continue
        share = t.get("share")
        if share is not None and pct_text(share) == zero:
            continue
        return t
    return None


def headline_for(top: dict, measured: int, waits_planned: int) -> str:
    """Name the wait, its measurement scope and wait-point coverage."""
    share = top.get("share")
    pct = "?" if share is None else pct_text(share)
    w = top.get("waiter") or {}
    it = top.get("iterations") or {}
    over = ""
    first = (it.get("first") or {}).get("med")
    if it.get("mean_wait") is not None and it.get("n"):
        over = (f"; per-warp medians: mean {it['mean_wait']} cy over {it['n']} iterations"
                f", max {it.get('max_wait')} cy")
        if first is not None:
            over += f", first iteration {first} cy"
    elif first is not None and it.get("n"):
        over = (f"; per-warp medians over {it['n']} iterations: first "
                f"iteration {first} cy, last {top.get('median')} cy")
    elif it.get("n"):
        over = f", {it['n']} iterations counted"
    scope = top.get("wait_scope")
    span = (", last firing" if scope == "last_firing"
            else ", retained firings" if scope == "retained_firings"
            else f", {pct} of median kernel time")
    tot = ""
    if top.get("total") is not None:
        tot = f"; {top['total']} cy total from the producer's issue"
        if top.get("hidden") is not None:
            tot += f", {top['hidden']} cy hidden under other work"
    # Singular for exactly one, as the view's head line says it.
    points = "wait point" if waits_planned == 1 else "wait points"
    return (wait_name(w.get("text"), w.get("pc"),
                      top.get("producer"), top.get("producer_pc"),
                      kind=top.get("kind"), producer_count=top.get("producer_count", 1))
            + f" — median {top.get('median')} cy{' exposed' if tot else ''}"
              f"{span}{tot}{over} "
              f"({measured} of {waits_planned} {points} "
              f"measured)")


def attach_selection(doc: dict, selection: dict | None) -> dict:
    """Write the point selection into a ktime@1 document: top-level ``selection``
    echoes what was asked (repeatable), ``summary.selection`` what it did (forced points
    timed, skipped, left out). An empty selection changes nothing."""
    if not selection:
        return doc
    doc["selection"] = dict(selection.get("request") or {})
    out = {k: v for k, v in selection.items() if k != "request"}
    summary = doc.setdefault("summary", {})
    summary["selection"] = out
    return doc


def shard_rows(sm: dict, planned: list[PlannedPoint]):
    """Locality: ``[first, last]`` rows this shard's own points span, or None. Anchors ride
    every shard, so counting them would make every span the whole kernel."""
    by_pid = {pp.point.pid: pp.point for pp in planned}
    rows = [by_pid[pid].row for pid in (sm.get("points") or ())
            if pid in by_pid and not by_pid[pid].anchor]
    return [min(rows), max(rows)] if rows else None


def _sass_blocks(recs: list, per_point: list, planned: list[PlannedPoint]) -> list:
    """Every named span, timed or not, in request order."""
    sass_blocks = []
    row_of = {r["id"]: r for r in per_point}
    by_pid_pp = {pp.point.pid: pp for pp in planned}
    for rec in recs:
        b = {k: rec[k] for k in ("label", "block", "lines", "first_pc",
                                 "last_pc", "rows", "host", "shares_arrival")
             if k in rec}
        pid = rec.get("pid")
        r = row_of.get(pid) if pid is not None else None
        b["point"] = pid
        if not rec.get("timed"):
            b["why"] = rec.get("why") or "not timed"
        elif rec.get("counted"):
            # capture_mode counters: no shard times it; its sum and count are in counters
            b["counted"] = True
            b["slot"] = rec.get("slot")
        elif r is None or pid not in by_pid_pp:
            b["why"] = "no shard holds its point"
        elif "block_cycles" in r:
            pp = by_pid_pp[pid]
            b["cycles"] = r["block_cycles"]
            b["const"] = _const(pp)
            b["fired"] = r["fired"]
            b["warps"] = r["warps"]
            if r.get("loop_capture") == "log":
                b["scope"] = "retained_firings"
            elif pp.point.loop_header is not None:
                b["scope"] = "last_firing"
            if "groups" in r:
                b["groups"] = {tag: st for tag, st in r["groups"].items()}
        else:
            b["why"] = ("no warp fired both of its stamps"
                        if r.get("fired") else "it never fired")
        sass_blocks.append(b)
    return sass_blocks


def _load_instructions(texts, pcs) -> Optional[list]:
    """A static census of load sites, not a dynamic completion count or a cache-miss verdict."""
    if not texts:
        return None
    return [{"pc": pcs[i] if pcs and i < len(pcs) else None, "row": i, "text": str(text)}
            for i, text in enumerate(texts)
            if re.match(r"^(?:@\S+\s+)?(?:LDG|LDGSTS|UTMALDG)(?:\.|\s)", str(text).strip())]


def _headline(ranked, planned, points_measured, waits_planned, sass_blocks, marks_out,
              top_waits, counts) -> str:
    lead = lead_wait(ranked, {pp.point.pid for pp in planned
                              if getattr(pp.point, "mark_host", False)})
    if lead is not None:
        return headline_for(lead, points_measured, waits_planned)
    if sass_blocks:
        return block_headline(sass_blocks)
    if marks_out:
        return marks_headline(marks_out)
    if top_waits:
        return headline_for(top_waits[0], points_measured, waits_planned)
    return empty_headline(counts)


def assemble(arch: str, kernel: str, planned: list[PlannedPoint],
             merged: dict, texts, pcs, overhead: dict,
             shards_meta: list[dict], base_run: dict,
             selection: dict | None = None,
             warps_total: int | None = None,
             warps_excluded: int | None = None,
             clock_ghz: dict | None = None) -> dict:
    """-> the kernelscope/ktime@1 document.

    ``clock_ghz``: ``timebase.clock_rate``'s record, as ``summary.clock_ghz``; None without
    a timer. ``selection``: the build's point-selection record, echoed by
    :func:`attach_selection` (runner.run_build passes it, so every surface gets one
    document). ``warps_total``: the grid's warp count; ``warps[]`` holds the warps
    with a slot, so the difference is the filter's exclusion unless ``warps_excluded`` says
    otherwise (a counted cap's drops are not exclusions)."""
    by_pid = {pp.point.pid: pp for pp in planned}
    # Ledger: the planner's predicted added cycles, summed over "+N cy" perturbations.
    added = 0
    for pp in planned:
        m = re.match(r"\+(\d+) cy", pp.perturbation or "")
        if m:
            added += int(m.group(1))
    overhead = {**overhead, "added_cycles": added}
    # ``measured`` compares the detailed variant with the entry/exit-only duration
    # control; the original kernel's runtime perturbation stays unmeasured.
    meas = overhead.get("measured") or {}
    if meas.get("worst_ratio") is not None:
        overhead["measured_ratio"] = meas["worst_ratio"]
    if meas.get("worst_with_exit_ratio") is not None:
        overhead["measured_with_exit_ratio"] = meas["worst_with_exit_ratio"]
    otext = overhead_text(meas, overhead)
    sdrift = merged.get("shard_drift") or {}
    per_res = (merged.get("anchor_drift") or {}).get(
        "residual_per_shard") or {}
    shards_meta = [
        {**sm, "anchor_drift": sdrift.get(
            sm.get("id"), {"max_cycles": 0, "tolerance": 0, "ok": True}),
         # What a position from this shard carries against shard 0 (a cross-shard delta
         # carries both numbers; within a shard it is exact).
         "residual_cycles": int(per_res.get(sm.get("id"), 0) or 0),
         # Locality: the rows this shard's own points span.
         "rows": shard_rows(sm, planned)}
        for sm in shards_meta]
    entry = next((pp for pp in planned if pp.point.kind == "entry"), None)
    exits = [pp for pp in planned if pp.point.kind == "exit"]
    pts_json = [point_json(pp, texts, pcs) for pp in planned]

    # One clock word per capture (a pair owns two), dense in id order; cols[k]
    # is word k's entry-relative column, None where unfired.
    cols = []
    by_slot = {}
    for pp, pj in zip(planned, pts_json):
        pid = pp.point.pid
        if pp.home_pre is not None:
            pj["slots"] = [len(cols), len(cols) + 1]
            cols.append(merged["points"].get(pre_pid(pid)))
            by_slot[pid] = len(cols)
            cols.append(merged["points"].get(pid))
        else:
            pj["slots"] = [len(cols)]
            by_slot[pid] = len(cols)
            cols.append(merged["points"].get(pid))
        if pp.home_prod is not None and pp.home_prod.slots and "producer_stamp" in pj:
            # The producer word rides after the point's own; ``slots`` keeps its two-word
            # meaning (post = slots[-1]), so the word is named here. A firing-log producer
            # entry has no word.
            pj["producer_stamp"]["slot"] = len(cols)
            cols.append(merged["points"].get(prod_pid(pid)))
    # Immediate: rings ride after every stamp word, each followed by its counter.
    rings = merged.get("rings") or {}
    # Counts and cycle totals, never clocks: never made entry-relative.
    raw_words: set = set()
    for pp, pj in zip(planned, pts_json):
        r = rings.get(pp.point.pid)
        if not r:
            continue
        pj["ring"] = {"start": len(cols), "size": r["entries"],
                      "words": len(r["words"]),
                      "count": len(cols) + len(r["words"]),
                      "layout": r["layout"]}
        cols += list(r["words"])
        # A counter of 0 means the point never fired in that warp: unfired like any zero.
        raw_words.add(len(cols))
        cols.append([c or None for c in r["count"]])
    # THE LOOP CLOCK: per loop, the iteration count (raw) and the start clock (a
    # clock: entry-relative and aligned like a stamp), two columns after the rings.
    loops_json: list = []
    # A loop's points are those whose stamps hold the warp's last iteration: a lane-varying
    # stamp in a regular register is one elected lane's last firing, which can be an earlier
    # iteration of the warp (demo_loop_trace on sm_89), so it neither ends the box nor lights.
    # A direct capture's word is the warp's last store, whichever lanes made it.
    in_doc = {pp.point.pid for pp in planned
              if not pp.point.lane_varying
              or all(h.storage == STORAGE_STORE
                     or str((h.regs_final() or ("",))[0]).startswith("UR")
                     for h in (pp.home_pre, pp.home) if h is not None)}
    for h, lr in sorted((merged.get("loops") or {}).items()):
        count_col = len(cols)
        raw_words.add(count_col)
        cols.append([c or None for c in lr["count"]])
        rec = {"header_row": h, "header_pc": lr.get("header_pc"),
               "latches": lr.get("latches"), "mode": "last", "reset": True,
               "count": count_col,
               "points": [p for p in (lr.get("points") or ()) if p in in_doc],
               "registers": list(lr.get("registers") or ()), "cost": lr.get("cost"),
               "shard": lr.get("shard")}
        # THE EVERY-ITERATION POINTS: the only stamps that end the box. A record from before
        # them has none, so it summarises nothing.
        if lr.get("every") is not None:
            rec["every"] = [p for p in lr["every"] if p in rec["points"]]
        if lr.get("entry_cost") is not None:
            rec["entry_cost"] = lr["entry_cost"]     # the start rows, once per entry
        if lr.get("start") is not None:
            rec["start"] = len(cols)
            cols.append(list(lr["start"]))
            if lr.get("last") is not None:      # THE PASS STORE: the last pass's clock
                rec["last"] = len(cols)
                cols.append(list(lr["last"]))
            summ = loop_clock_summary(lr, merged["points"], rec.get("every") or ())
            if summ:
                rec["summary"] = summ
        loops_json.append(rec)
    # The smem ring's words ride last and stay raw; decode_smem_ring reads them per warp.
    sr = merged.get("smem_ring")
    if sr:
        s0 = int(sr["start"])
        nw = int(sr["count"]) - s0 + 1
        if sr.get("drain"):
            # The drained ring's 4 head words, the first of them the byte count.
            nw = 4
        elif int(sr.get("shadow_start", -1)) >= 0:
            # Control: the shadow copy, one range from the ring's first word to the
            # shadow's last (alignment words ride along).
            nw = int(sr["shadow_start"]) + int(sr["bytes"]) // 4 - s0
        # The public clocks[] index of the raw ring words: shard slot offsets do not survive
        # the relocation.
        for sm in shards_meta or ():
            if sm.get("ring"):
                sm["ring"]["clocks_start"] = len(cols)
                sm["ring"]["clocks_count"] = len(cols) + int(sr["count"]) - s0
                if int(sr.get("shadow_start", -1)) >= 0:
                    sm["ring"]["clocks_shadow"] = (
                        len(cols) + int(sr["shadow_start"]) - s0)
        for j in range(nw):
            raw_words.add(len(cols))
            cols.append([(wm["clocks"][s0 + j]
                          if s0 + j < len(wm["clocks"]) else None)
                         for wm in merged["warps"]])
    overhead = {**overhead, "added_cycles": overhead["added_cycles"]
                + sum(int(lp.get("cost") or 0) for lp in loops_json)}
    warps = []
    entry_col = merged["points"].get(entry.point.pid) if entry else None
    relative = bool(merged.get("relative"))
    # A relative merge's words go in as they are: one numpy transpose instead of a Python
    # step per warp and word; None falls back to the loop below.
    memo: dict = {}
    grid = (_clock_grid(cols, len(merged["warps"]), memo) if relative else None)
    for w, wm in enumerate(merged["warps"]):
        e = entry_col[w] if entry_col else None
        if grid is not None:
            clocks, fired = grid[0][w], grid[1][w]
        else:
            clocks, fired = [], []
            for k, col in enumerate(cols):
                c = col[w] if col is not None and w < len(col) else None
                if c is None:
                    clocks.append(0)
                    fired.append(False)
                else:
                    # A raw word is a count or total, never measured from the entry.
                    clocks.append(c if (relative or e is None
                                        or k in raw_words) else rel(c, e))
                    fired.append(True)
        row = {"slot": w, "smid": wm["smid"],
               "exit_id": wm["exit_id"], "flags": wm["flags"]}
        if wm.get("rank") is not None:
            # Ring law: the record's finish rank (counted mode).
            row["rank"] = wm["rank"]
        if "warp" in wm:
            # Which warp of which block wrote the record.
            row.update(warp=wm["warp"], cta=wm.get("cta"),
                       warp_in_cta=wm.get("warp_in_cta"))
        if "exit_ns" in wm:
            # The exit-time global timer (ns): what ordered the warps grid-wide.
            row["exit_ns"] = wm["exit_ns"]
        if "exit_block" in wm:
            # The exit block's own slice {start, end} in entry-relative cycles (None when
            # not captured), plus {start_ns, end_ns} with a time base.
            row["exit_block"] = wm["exit_block"]
        if "t0_ns" in wm:
            # Timebase: entry and exit in ns, in the reference launch's timer domain.
            row["t0_ns"] = wm["t0_ns"]
            row["t_exit_ns"] = wm.get("t_exit_ns")
        if "t0_cy" in wm:
            row["t0_cy"] = wm["t0_cy"]
            row["clock_end"] = wm["clock_end"]
        if "group" in wm:
            row["group"] = wm["group"]
        row.update(rel_to_entry=e is not None, clocks=clocks, fired=fired)
        warps.append(row)
    group_row = [w.get("group") for w in warps]
    has_groups = any(g for g in group_row)

    def by_group(vals_by_warp: list, stats=_stats) -> dict:
        """{"early": stats, "late": stats} over each group's warps (a warp in both counts in
        both); an empty group is None."""
        out = {}
        for tag in ("early", "late"):
            v = [x for x, g in zip(vals_by_warp, group_row)
                 if x is not None and g in (tag, "both")]
            out[tag] = stats(v) if v else None
        return out

    per_point, top = [], []
    total_med = None
    total_stats = None
    total_groups = None
    # per warp, entry to last exit stamp: a ring or log sample past it is outside the warp's
    # lifetime (direct_log.outside_lifetime); covered: each wait with a share, per warp
    per_warp_total, covered = [], []
    if entry and exits:
        for w in warps:
            xs = [w["clocks"][by_slot[x.point.pid]] for x in exits
                  if x.point.pid in by_slot
                  and w["fired"][by_slot[x.point.pid]]] \
                if w["rel_to_entry"] else []
            per_warp_total.append(max(xs) if xs else None)
        totals = [t for t in per_warp_total if t is not None]
        if totals:
            total_stats = _stats(totals)
            total_med = total_stats["med"]
        if has_groups:
            total_groups = by_group(per_warp_total)
    ring_samples: dict = {}
    drain_img = _drain_image(sr, merged.get("drain")) if sr else None
    drained = []
    if sr:
        const_of = {pp.point.pid: _const(pp) for pp in planned}
        total_const_of = {pp.point.pid: pp.total_const for pp in planned
                          if pp.total_const is not None}
        global_rings = merged.get("global_rings")
        for w, wm in enumerate(merged["warps"]):
            end = per_warp_total[w] if per_warp_total else None
            if drain_img is not None:
                warps[w]["ring"], per_pid, wd = decode_drained_ring(
                    sr, wm, drain_img, const_of, total_const_of, end=end)
                drained.append(wd)
            else:
                rw = (global_rings[w]
                      if global_rings is not None and w < len(global_rings) else None)
                warps[w]["ring"], per_pid = decode_smem_ring(
                    sr, wm, const_of, total_const_of, end=end, ring_words=rw)
            for pid, recs in per_pid.items():
                ring_samples.setdefault(pid, {})[w] = recs
    # The direct firing log, decoded per warp.
    dlog = merged.get("direct_log")
    log_logs: list = []
    log_logged: set = set()
    log_fallback: dict = {}
    if dlog:
        from . import direct_log as dl
        loop_pids = [pp.point.pid for pp in planned
                     if pp.point.loop_header is not None
                     and pp.point.kind not in ("entry", "exit")]
        marked = [pp.point.pid for pp in planned
                  if any(h is not None and isinstance(h.store, dict)
                         and h.store.get("log")
                         for h in (pp.home, pp.home_pre))]
        log_logged, log_fallback = dl.logged_points(dlog, marked, loop_pids)
        log_logs = dl.decode_warps(
            dlog, merged["warps"],
            pairs=({int(p) for p in dlog["pairs"]} if dlog.get("pairs")
                   is not None else
                   {pp.point.pid for pp in planned
                    if pp.home_pre is not None and pp.point.pid in log_logged}),
            spans={pp.point.pid for pp in planned
                   if pp.point.kind in SPAN_KINDS and pp.point.pid in log_logged},
            known=log_logged,
            const_of={pp.point.pid: _const(pp) for pp in planned},
            entry_slot=dlog.get("entry_slot"), ends=per_warp_total or None,
            total_const_of={pp.point.pid: pp.total_const for pp in planned
                            if pp.total_const is not None})
        for w, lg in enumerate(log_logs):
            warps[w]["log_events"] = lg["events"] if lg else None
            warps[w]["log_dropped"] = lg["dropped"] if lg else None
            warps[w]["log"] = ({k: lg[k] for k in ("kept", "full", "samples")}
                               if lg else None)
        for pp, pj in zip(planned, pts_json):
            pid = pp.point.pid
            if pid in log_logged:
                pj["loop"] = pj["loop_mode"] = "log"
                pj["log"] = {"tag": pid + 1, "K": int(dlog["K"]),
                             "overflow": dlog.get("overflow") or "ring"}
            elif pid in log_fallback:
                pj["log_fallback"] = log_fallback[pid]
    warnings = dedupe_warnings(list(merged.get("warnings") or []))
    if sr:
        # A wrapped ring says so once, with the points and the fix. A drained ring
        # that lost waits reads as wrapped too, but its line is the one that counts them.
        note = (_drain_lost(drained, drain_img, sr) if drain_img is not None
                else smem_ring_wrap_note(warps, sr))
        if note:
            warnings.append(note)
        # Packed waits past the 24-bit field are flags, and the warnings say how many.
        note = smem_ring_saturated_note(warps)
        if note:
            warnings.append(note)
    log_summary = None
    if dlog:
        log_summary = dl.summary(dlog, log_logs, log_logged, log_fallback)
        note = dl.overflow_note(log_summary)
        if note:
            warnings.append(note)
    pj_of = {id(pp): pj for pp, pj in zip(planned, pts_json)}
    kept_rings: list = []  # immediate rings that kept only each warp's last firings
    for pp in planned:
        pid = pp.point.pid
        # The row names its words, so no reader indexes ``warps[].clocks`` by
        # the point's position.
        row = {"id": pid, "kind": pp.point.kind,
               "slots": list(pj_of[id(pp)].get("slots") or [])}
        col = merged["points"].get(pid, [])
        fired = sum(map(operator.is_not, col, repeat(None)))
        row["fired"] = fired
        row["warps"] = len(col)
        per_warp = None
        if pp.home_pre is not None and fired:
            pre = merged["points"].get(pre_pid(pid))
            if pre:
                const = _const(pp)
                got = _pair_waits(pre, col, const, memo)
                if got is not None:
                    waits, per_warp = got
                else:
                    waits, per_warp = [], []
                    for a, b in zip(pre, col):
                        if a is not None and b is not None:
                            waits.append(max(0, rel(b, a) - const))
                            per_warp.append(waits[-1])
                        else:
                            per_warp.append(None)
                if waits and pp.point.kind in SPAN_KINDS:
                    # A span's cycles are its cost, outside every wait ranking.
                    row["block_cycles"] = block_stats(waits)
                    if has_groups:
                        row["groups"] = by_group(per_warp, wait_stats)
                elif waits:
                    row["wait_cycles"] = wait_stats(waits)
                    if has_groups:
                        # The same wait over the early and late warps.
                        row["groups"] = by_group(per_warp, wait_stats)
        lat = _latency(pp, merged, col)
        if lat is not None:
            row["latency"] = lat["stats"]
            pj_of[id(pp)]["latency"] = lat["point"]
            if lat["point"]["producer_after_wait"]:
                warnings.append(
                    f"point {pid}: no producer stamp total on "
                    f"{lat['point']['producer_after_wait']} warp(s): the "
                    f"producer stamp is later than the wait's stamp there "
                    f"(the producer fired again after the wait's last "
                    f"firing); the exposed wait stands")
        r = rings.get(pid)
        if r is not None:
            ring_stats(row, r, _const(pp), per_warp_total)
            if row.get("kept"):
                kept_rings.append((pid, row["kept"]))
        if pp.smem_ring is not None and sr:
            # Every kept smem ring firing; fired/warps come from the samples.
            by_warp = ring_samples.get(pid, {})
            row["fired"] = sum(1 for v in by_warp.values() if v)
            row["warps"] = len(warps)
            smem_ring_stats(row, by_warp, len(warps),
                            int(sr["slots"]),
                            any((w.get("ring") or {}).get("wrapped")
                                for w in warps))
            if "latency" in row:
                pj_of[id(pp)]["latency"] = _kept_latency(row["latency"])
            r = r or {"smem": True}
        if dlog and pid in log_logged:
            # Every kept firing of the direct log.
            dl.point_stats(row, pid, log_logs, int(dlog["K"]),
                           (pid in {int(p) for p in dlog["pairs"]}
                            if dlog.get("pairs") is not None
                            else pp.home_pre is not None), wait_stats,
                           block_stats if pp.point.kind in SPAN_KINDS else None)
            if "latency" in row:
                # The log's producer entries, as the smem ring's samples above.
                pj_of[id(pp)]["latency"] = _kept_latency(row["latency"])
                late = row["latency"].get("producer_after_wait") or 0
                if late:
                    # As loops 'last' warns, counted per logged firing.
                    warnings.append(
                        f"point {pid}: no producer stamp total on {late} logged firing(s): the "
                        f"producer stamp reads later than the wait's stamp there; the exposed "
                        f"wait stands")
            r = r or {"log": True}
        elif dlog and pid in log_fallback:
            row["loop_capture"] = "last_firing"
            row["log_fallback"] = log_fallback[pid]
        if "wait_cycles" in row:
            if pp.point.loop_header is not None or r is not None:
                row["wait_scope"] = "retained_firings" if r is not None else "last_firing"
                row["share"] = None
            elif total_med:
                row["share"] = round(row["wait_cycles"]["med"] / total_med, 4)
                covered.append(per_warp or [])
            top.append((row["wait_cycles"]["med"], pp, row))
        per_point.append(row)
    warnings.extend(ring_kept_notes(kept_rings))
    top.sort(key=lambda t: -t[0])
    # each warp's measured waits over its own lifetime, then the median over the warps
    lives = [(i, t) for i, t in enumerate(per_warp_total) if t]
    cover = (float(np.median([sum(c[i] or 0 for c in covered if i < len(c)) / t
                              for i, t in lives])) if lives else None)

    def ranked_entry(med, pp, row) -> dict:
        pt = pp.point
        prod = (pt.producers[0] if pt.producers
                and not (pt.kind == "sb_wait" and len(pt.producers) > 1) else None)
        # {point, median, share, warps} (+ waiter, producer); a loop's per-firing
        # median is not its aggregate share.
        return {
            "point": pt.pid, "median": med, "share": row.get("share"),
            # The highest wait any one measurement saw (the UI's "max").
            "max": row["wait_cycles"]["max"],
            "kind": pt.kind, "producer_count": len(pt.producers),
            **({"wait_scope": row["wait_scope"]} if "wait_scope" in row else {}),
            "warps": row["wait_cycles"]["n"],
            # Where the wait is: the waiting instruction itself.
            "waiter": {"row": pt.row, "pc": pt.pc,
                       "text": _row_text(pt, texts)},
            "producer": (prod.text if prod else None),
            "producer_pc": (prod.pc if prod else None),
            "producer_line": (prod.line if prod else None),
            "producer_class": (prod.lat_class if prod else None),
            # Stats: what the aggregates say about the whole loop.
            "iterations": row.get("iterations"),
            # Total and hidden latency medians, with a producer stamp.
            **({"total": (row["latency"]["total"]["med"]
                          if row["latency"].get("total") else None),
                "hidden": (row["latency"]["hidden"]["med"]
                           if row["latency"].get("hidden") else None)}
               if "latency" in row else {}),
            **({"groups": {tag: (st["med"] if st else None)
                           for tag, st in row["groups"].items()}}
               if "groups" in row else {})}

    # Every measured wait, largest first: the summary lists eight, the headline's lead is
    # looked for over all of them.
    ranked = [ranked_entry(med, pp, row) for med, pp, row in top]
    top_waits = ranked[:8]

    # Planned vs measured: markers never make a wait, so "9 points" alone overstates.
    points_measured = sum(1 for r in per_point if "wait_cycles" in r)
    waits_planned = sum(1 for r in per_point if r["kind"] in WAIT_KINDS)
    overhead = {**overhead, "points_planned": len(per_point),
                "waits_planned": waits_planned,
                "points_measured": points_measured}

    recs = list(((selection or {}).get("sass_blocks")) or [])
    sass_blocks = _sass_blocks(recs, per_point, planned)
    # Every named mark and bracket in request order; a mark's number is its same-launch
    # arrival.
    mark_recs = list(((selection or {}).get("marks")) or [])
    marks_out, mark_intervals = [], []
    if mark_recs:
        # The emitter's stamp side wins over the plan's prediction.
        side = {pp.point.pid: pp.mark_stamp for pp in planned
                if getattr(pp, "mark_stamp", None)}
        mark_recs = [dict(r, stamp=side[r["pid"]])
                     if r.get("kind") == MARK and r.get("pid") in side
                     else r for r in mark_recs]
        selection = dict(selection, marks=mark_recs)
        cols_m, info_m = mark_columns(planned, merged, ring_samples,
                                      len(warps), log_logs, log_logged)
        marks_out, mark_intervals = mark_summary(mark_recs, cols_m, info_m)
    # the counts, defined once, read here and by every surface after.
    counts = run_counts(per_point, marks_out if mark_recs else None,
                        sass_blocks if recs else None,
                        (selection or {}).get("left_out")
                        if isinstance((selection or {}).get("left_out"), list) else None,
                        log_unattributed(log_logs)
                        if any(isinstance(lg, dict) for lg in log_logs or ()) else None)
    headline = _headline(ranked, planned, points_measured, waits_planned, sass_blocks,
                         marks_out, top_waits, counts)
    # Stats/totals fell back to 'last' and the smem ring fits: the driver's offer.
    offer = ring_offer_of(selection)
    if offer:
        headline += f" — {offer}"
    # A quiet overhead stays in the summary line, a loud one rides the headline.
    we_r = meas.get("worst_with_exit_ratio")
    unsettled = not settle_text(overhead)
    if otext and (meas.get("worst_ratio") or 0) > OVERHEAD_LOUD:
        headline += (f" — overhead x{meas['worst_ratio']:.2f} vs the "
                     f"duration control at the selected declaration"
                     + (f" (x{we_r:.2f} with exit block)"
                        if we_r is not None and unsettled else ""))
    elif otext and we_r is not None and we_r > OVERHEAD_LOUD and unsettled:
        headline += (f" — overhead x{meas['worst_ratio']:.2f} in-body, "
                     f"x{we_r:.2f} with exit block vs the duration control "
                     f"at the selected declaration")

    doc = attach_selection({
        "schema": SCHEMA, "arch": arch, "kernel": kernel,
        "clock": {"sr": "SR_CLOCKLO", "domain": "per-SM",
                  # The wrap at this arch's nominal clock.
                  "wrap": clock_wrap_text(arch),
                  "sentinel": "clock 0 = unfired (1-in-2^32 ambiguity)",
                  **({"timer": {
                      "sr": "SR_GLOBALTIMERLO", "domain": "grid",
                      "tick_ns": clock_ghz["tick_ns"],
                      "wrap": "2^32 ns = 4.29 s; unwrapped around the "
                              "launch's median timer word, exact while "
                              "the launch's words lie within 2.1 s of it",
                      "entry": "warps[].t0_ns = timer - (clock - entry) "
                               "/ summary.clock_ghz.body, the mean of "
                               "the two block pairs (body = the body's "
                               "rate measured from the entry timer and "
                               "the block's start pair, else the nominal, "
                               "else mean when a block spans the rule, "
                               "else the block starts' cross-warp rate: "
                               "body_source says which)"}}
                     if clock_ghz else {})},
        "points": pts_json,
        "load_instructions": _load_instructions(texts, pcs),
        "loops": loops_json,
        "warps": warps,
        "warps_total": (len(warps) if warps_total is None else warps_total),
        "warps_captured": sum(1 for w in warps if w["exit_id"]),
        "warps_excluded_by_filter": (
            warps_excluded if warps_excluded is not None
            else 0 if warps_total is None else warps_total - len(warps)),
        "summary": {"headline": headline, "overhead_text": otext,
                    "top_waits": top_waits,
                    "points_planned": len(per_point),
                    "waits_planned": waits_planned,
                    "points_measured": points_measured,
                    "counts": counts,
                    "per_point": per_point,
                    "total_cycles": total_stats,
                    "total_cycles_med": total_med,
                    **({"sass_blocks": sass_blocks} if sass_blocks else {}),
                    **({"marks": marks_out, "mark_intervals": mark_intervals}
                       if mark_recs else {}),
                    **({"total_cycles_groups": total_groups}
                       if has_groups and entry and exits else {}),
                    "clock_ghz": clock_ghz,
                    **({"direct_log": log_summary} if log_summary else {}),
                    "provenance": "measured (silicon-calibrated engine)"},
        "overhead": overhead,
        "shards": shards_meta,
        "anchor_drift": merged.get("anchor_drift", {}),
        "warnings": warnings,
        # The warnings with a stable code, severity and fix; the UI groups on ``code``.
        "warnings_coded": coded_warnings(warnings),
        "base_run": base_run,
    }, selection)
    loop_last_note(doc)
    wait_coverage_note(doc, cover)
    return doc


def ring_offer_of(selection) -> Optional[str]:
    """The text of ``selection.loops.ring_offer``, or None."""
    loops = (selection or {}).get("loops") if isinstance(selection, dict) else None
    ro = loops.get("ring_offer") if isinstance(loops, dict) else None
    text = ro.get("text") if isinstance(ro, dict) else None
    return text if isinstance(text, str) and text else None


def loop_last_note(doc: dict) -> dict:
    """With loops "last" a loop point keeps its last firing only: ``summary.loop_uncaptured``
    records the warps' life share in uncaptured iterations, and at LOOP_WARN_SHARE or more the
    headline ends with a warning and the loops "immediate" / "ring" suggestion. Warn only."""
    from .. import ktime_digest
    s = doc.get("summary")
    if not isinstance(s, dict):
        return doc
    lu = ktime_digest.loop_uncaptured_view(doc)
    if lu is None:
        return doc
    s["loop_uncaptured"] = lu
    # A ring offer already says what to do; the advice is not said twice.
    if lu.get("warn") and lu.get("text") and not ring_offer_of(s.get("selection")):
        s["headline"] = f"{s.get('headline')} — {lu['text']}"
    return doc


# a capture whose measured waits explain less of the median warp than this says so.
WAIT_COVERAGE_WARN = 0.5


def wait_coverage_note(doc: dict, cover: Optional[float]) -> dict:
    """When wait points were left out of the build or never fired, and the measured
    waits cover under WAIT_COVERAGE_WARN of the median warp (``cover``: each warp's measured
    waits over its own lifetime, the median over the warps), the headline says both, as facts.
    A loop wait has no share of the warp, so a capture with one, or with the loops "last"
    warning, is left alone."""
    from ..ktime_coverage import omitted_waits
    s = doc.get("summary")
    if cover is None or cover >= WAIT_COVERAGE_WARN or not isinstance(s, dict) \
            or (s.get("loop_uncaptured") or {}).get("warn"):
        return doc
    per = [r for r in s.get("per_point") or [] if isinstance(r, dict)]
    if any(r.get("wait_scope") for r in per):
        return doc
    # an unread direct-log point may have fired: only unfired_ids' points never did
    never = set(unfired_ids(per, bool((s.get("counts") or {}).get("log_unattributed"))))
    waits = [r for r in per if r.get("kind") in WAIT_KINDS]
    n_never = sum(1 for r in waits if r.get("id") in never)
    gone = (omitted_waits(doc) or (0, ()))[1]
    # a point that kept one stamp was built; only its wait is unmeasured
    n_gone = sum(1 for r in gone if not r.get("wait_lost"))
    n_one = len(gone) - n_gone
    exposed = "its exposed wait is" if n_one == 1 else "their exposed waits are"
    said = ([f"{n_never} of the {len(waits)} planned wait points never fired"] if n_never else
            []) + ([f"{n_gone} selected wait point{'' if n_gone == 1 else 's'} "
                    f"{'was' if n_gone == 1 else 'were'} left out of the build"] if n_gone else []
                   ) + ([f"{n_one} planned wait point{'' if n_one == 1 else 's'} kept one stamp, "
                         f"so {exposed} not measured"] if n_one else [])
    if said:
        note = f"the measured waits cover {pct_text(cover)} of the median warp; " + \
            " and ".join(said)
        s["wait_coverage"] = {"share": round(cover, 4), "text": note}
        s["headline"] = f"{s.get('headline')} — {note}"
    return doc


def _warps_filtered(doc: dict, sizing: Optional[dict]) -> bool:
    """Did the capture run under a warps filter, by any record of it (summary, request or
    sizing)? Not ``warps_excluded_by_filter``, which also counts warps that wrote nothing."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    sel = s.get("selection") if isinstance(s.get("selection"), dict) else {}
    req = doc.get("selection") if isinstance(doc.get("selection"), dict) else {}
    plan = doc.get("instrumentation_plan")
    preq = plan.get("request") if isinstance(plan, dict) else None
    return bool(sel.get("warps") or req.get("warps")
                or (isinstance(preq, dict) and preq.get("warps"))
                or (sizing or {}).get("warps"))


def _size_every_warp(sizing: dict, budget: Optional[int] = None,
                     want: Optional[int] = None,
                     log_k: Optional[int] = None) -> Optional[dict]:
    """``direct.size_record`` on a build's ``direct.log.sizing`` over every warp (``budget``:
    another read-back budget; ``want``: entries wanted; ``log_k``: K pinned as a request pins it,
    ``direct_log.pinned_size``), with the build's basis, dual-copy words and ``dual_copy``, or
    None if unreadable."""
    from . import direct as direct_mod
    from . import direct_log, dual
    from .model import KtimeError
    b = sizing.get("budget_bytes") if budget is None else budget
    try:
        with dual.copy_mode(sizing.get("dual_copy")):
            if log_k is not None:
                return direct_log.pinned_size(dict(sizing, warps=None), int(b), int(log_k))
            dw = sizing.get("dual_words_per_warp")
            return direct_mod.size_record(
                int(b), int(sizing["words_per_warp"]), grid=sizing["grid"],
                block=sizing["block"], warps=None, loops="immediate",
                want_log_k=want, exits=int(sizing.get("exits") or 0),
                basis=str(sizing.get("basis") or "estimate"),
                dual_words_per_warp=None if dw is None else int(dw))
    except (KtimeError, KeyError, TypeError, ValueError):
        return None


def _readback_for(sizing: dict, firings: int,
                  log_k: Optional[int] = None) -> Optional[int]:
    """The least ``readback_bytes`` whose every-warp record logs ``firings`` entries by the
    build's K law (or, with ``log_k`` pinned, fits at that K), up to the transport cap;
    None past it or when the build's budget already does."""
    from .. import mcp_exec as _mx

    def keeps(b: int) -> bool:
        if log_k is not None:
            s = _size_every_warp(sizing, budget=b, log_k=log_k)
            return bool(s) and s["fits"]
        s = _size_every_warp(sizing, budget=b)
        return bool(s) and s["fits"] and (s["log_k"] or 0) >= int(firings)
    try:
        lo, hi = int(sizing["budget_bytes"]), int(_mx._HEAD_FULL_MAX_BYTES)
    except (KeyError, TypeError, ValueError):
        return None
    if lo >= hi or keeps(lo) or not keeps(hi):
        return None
    while hi - lo > 1:  # keeps(hi), not keeps(lo)
        mid = (lo + hi) // 2
        if keeps(mid):
            hi = mid
        else:
            lo = mid
    return hi


# Why an overflow fix offers no range on a per-point-rebuild plan (a rebuild cannot route a
# warp outside a range; driver.direct_fit_advice says it the same way).
REBUILD_NO_RANGE = ("a warps range would not build: this plan rebuilds the "
                    "record address at every point, and the per-point rebuild "
                    "refuses ranges")


def overflow_fix(doc: dict) -> Optional[dict]:
    """FEEDBACK_c53 4: the clause a direct-mode lens headline adds when its log overflowed and
    no warps filter is on: the least ``readback_bytes`` that keeps every firing on every warp
    (up to the cap), or a warps range in the same budget (the remedy's, worded by
    ``driver.direct_fit_text`` from ``direct.log.sizing``; without sizing the warning's own
    words). Past LOG_K_MAX firings it says each keeps LOG_K_MAX. A per-point-rebuild plan
    offers readback_bytes only, and why. None when nothing was lost, under a filter, outside
    direct mode, or with nothing to name.

    Under a pinned ``log_k`` every fix raises it to the K that holds the firings
    (``direct_log.log_k_raise``, the remedy's rule), alone when the same budget holds it, else
    with the least readback_bytes or the widest range that fits at it.

    No overhead claim: a range leaves captured warps' rows alone, and the dual copy
    runs excluded warps' original code while its single-copy fallback instruments every warp
    (Llama: x4.3-x5.61 with a range, x3.28 without).

    -> {text, warps, log_k, readback_bytes, K, firings}"""
    if not isinstance(doc, dict) or doc.get("capture_mode") != "direct":
        return None
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    dlog = s.get("direct_log")
    if not isinstance(dlog, dict) or not dlog.get("overflowed"):
        return None
    plan = doc.get("instrumentation_plan")
    pdirect = plan.get("direct") if isinstance(plan, dict) else None
    pdirect = pdirect if isinstance(pdirect, dict) else {}
    plog = pdirect.get("log") if isinstance(pdirect.get("log"), dict) else {}
    sizing = plog.get("sizing") if isinstance(plog.get("sizing"), dict) else None
    if _warps_filtered(doc, sizing):
        return None
    from . import direct as direct_mod
    from . import driver
    try:
        k, events = int(dlog["K"]), int(dlog["events_max"])
        over, n = int(dlog["warps_overflowed"]), int(dlog["warps"])
    except (KeyError, TypeError, ValueError):
        return None
    top = direct_mod.LOG_K_MAX
    rebuild = pdirect.get("record") == direct_mod.ADDR_REBUILD
    if sizing and sizing.get("log_k"):
        return _pinned_fix(sizing, k, events, over, n, rebuild)
    fit, rng, own = None, None, True  # own: worded by direct_fit_text
    if not rebuild:
        rem = dlog.get("remedy")
        if isinstance(rem, dict) and rem.get("warps"):
            got = (_size_every_warp(sizing, want=events) or {}).get("fit_ranges") \
                if sizing else None
            if got and got["warps"] == rem["warps"]:
                fit, rng = got, driver.direct_fit_text(got)
            else:
                # No sizing to word it from: the warning's own words.
                import json
                fit, own = rem, False
                rng = f"warps: {json.dumps(rem['warps'])} gives K={rem['log_k']}"
        elif events > top and k < top and sizing:
            got = (_size_every_warp(sizing, want=top) or {}).get("fit_ranges")
            if got:
                fit, rng = got, driver.direct_fit_text(got)
    need = _readback_for(sizing, min(events, top)) if sizing else None
    head = (f"the firing log overflowed on {over} of {n} warps at K={k} "
            f"(up to {events} firings a warp)")
    if events > top:
        lead = f"; K is at most {top}, so no setting keeps them all: "
        parts = [f"readback_bytes of at least {need} keeps {top} of them on "
                 f"every warp" if need else None,
                 f"{rng} keeps {top} of them in the same budget" if rng else None]
    else:
        lead = ": "
        parts = [f"readback_bytes of at least {need} keeps every firing on every "
                 f"warp" if need else
                 "a larger readback_bytes raises K on every warp"
                 if sizing is None and rng else None,
                 (f"{rng} keeps every firing in the same budget" if own
                  else f"{rng} in the same budget") if rng else None]
    parts = [p for p in parts if p]
    if not parts:
        return None
    text = head + lead + ", or ".join(parts) + (f" ({REBUILD_NO_RANGE})" if rebuild else "")
    return {"text": text, "warps": fit["warps"] if fit else None,
            "log_k": fit["log_k"] if fit else None, "readback_bytes": need,
            "K": k, "firings": events}


def _pinned_fix(sizing: dict, k: int, events: int, over: int, n: int,
                rebuild: bool) -> Optional[dict]:
    """:func:`overflow_fix` for a request that pinned ``log_k``:
    each fix sets ``log_k`` to the K that holds the firings, at most
    LOG_K_MAX."""
    from . import direct as direct_mod
    from . import direct_log, driver
    top = direct_mod.LOG_K_MAX
    keep = min(events, top)
    want = direct_log.log_k_raise(keep)
    if want <= k:
        return None        # the pin already is that K: nothing raises it
    every = ("keeps every firing" if events <= top
             else f"keeps {top} of them")
    same = _size_every_warp(sizing, log_k=want)
    if not same:
        return None
    fit, need, parts = None, None, []
    if same["fits"]:
        parts = [f"log_k {want} {every} on every warp in the same budget"]
    else:
        need = _readback_for(sizing, keep, log_k=want)
        if need:
            parts.append(f"log_k {want} with readback_bytes of at least {need} "
                         f"{every} on every warp")
        fit = None if rebuild else same.get("fit_ranges")
        if fit:
            parts.append(f"{driver.direct_fit_text(fit)} with log_k {want} "
                         f"{every} in the same budget")
    if not parts:
        return None
    head = (f"the firing log overflowed on {over} of {n} warps at K={k}, the "
            f"request's log_k (up to {events} firings a warp)")
    lead = (": " if events <= top else
            f"; K is at most {top}, so no setting keeps them all: ")
    text = head + lead + ", or ".join(parts) + (
        f" ({REBUILD_NO_RANGE})" if rebuild and need else "")
    return {"text": text, "warps": fit["warps"] if fit else None,
            "log_k": want, "readback_bytes": need, "K": k, "firings": events}

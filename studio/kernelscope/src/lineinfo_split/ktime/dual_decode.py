"""Dual-copy direct capture: the decode and the report (docs/KTIME_PLAN.md D17/D18).

Warps in the filter's ranges run the instrumented copy (direct words and firing log); every
other warp runs the original with lifetime stamps. One buffer, the appended parameter:

- ``[0, 32)``: the file header.
- Region L at ``lifetime_off``: one 16-byte lifetime record per global warp
  (``lifetime.decode``), written by out-of-range warps at the original's EXITs; in-range
  warps leave theirs zero, and a zero out-of-range record is a warp that never ran.
- Region D at ``direct_off`` (``align_up(32 + 16 T, 32)``): the direct records, dense over the
  ranges' warps in range order (``slot_warp``), no discard slot.

The plan's ``plan_summary["direct"]["dual"]`` names the layout ({"lifetime_off",
"lifetime_slots", "lifetime_bytes", "direct_off", "direct_slots", "words_per_warp", "ranges"});
without it the build is single-copy. Region D goes through the single-copy reader as its own
buffer, region L through lifetime capture's reader and per-SM clock fit.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .model import FILE_HEADER, KtimeError

COPY_INSTRUMENTED, COPY_ORIGINAL = "instrumented", "original"
LIFETIME_BYTES = 16


def check_dual(dual: dict, raw_len: Optional[int] = None) -> dict:
    """The ``dual`` record validated -> ints; an unreadable record refuses, never reads as zeros."""
    try:
        d = {k: int(dual[k]) for k in ("lifetime_off", "lifetime_slots",
                                       "lifetime_bytes", "direct_off",
                                       "direct_slots", "words_per_warp")}
        ranges = [(int(a), int(b)) for a, b in dual["ranges"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise KtimeError("ktime_identity_gate",
                         f"direct.dual record unreadable ({exc!r})") from None
    t, n, w = d["lifetime_slots"], d["direct_slots"], d["words_per_warp"]
    why = None
    if d["lifetime_bytes"] != LIFETIME_BYTES:
        why = f"lifetime_bytes {d['lifetime_bytes']}, this decoder reads {LIFETIME_BYTES}"
    elif d["lifetime_off"] < FILE_HEADER:
        why = f"lifetime_off {d['lifetime_off']} lies inside the {FILE_HEADER}-byte header"
    elif d["direct_off"] < d["lifetime_off"] + LIFETIME_BYTES * t:
        why = (f"direct_off {d['direct_off']} overlaps the lifetime region "
               f"(ends at {d['lifetime_off'] + LIFETIME_BYTES * t})")
    elif t <= 0 or n < 0 or w < 4:
        why = f"lifetime_slots {t}, direct_slots {n}, words_per_warp {w}"
    elif any(a > b or a < 0 or b >= t for a, b in ranges):
        why = f"ranges {ranges} must be inclusive warp ranges inside 0..{t - 1}"
    elif sum(b - a + 1 for a, b in ranges) != n:
        why = (f"ranges {ranges} hold {sum(b - a + 1 for a, b in ranges)} "
               f"warps, direct_slots says {n}")
    elif len({x for a, b in ranges for x in range(a, b + 1)}) != n:
        why = f"ranges {ranges} overlap"
    if why is None and raw_len is not None:
        need = max(d["lifetime_off"] + LIFETIME_BYTES * t,
                   d["direct_off"] + 4 * w * n)
        if raw_len < need:
            why = f"buffer of {raw_len} bytes, the layout needs {need}"
    if why:
        raise KtimeError("ktime_identity_gate", f"direct.dual: {why}")
    d["ranges"] = ranges
    return d


def buffer_bytes(dual: dict) -> int:
    """The bytes the layout needs: the header, region L, region D."""
    d = check_dual(dual)
    return max(d["lifetime_off"] + LIFETIME_BYTES * d["lifetime_slots"],
               d["direct_off"] + 4 * d["words_per_warp"] * d["direct_slots"])


def slot_warp(slot: int, ranges) -> int:
    """The global warp region D's ``slot`` holds: its rank inside ``ranges``."""
    k = int(slot)
    for a, b in ranges:
        if k <= b - a:
            return a + k
        k -= b - a + 1
    raise KtimeError("ktime_identity_gate",
                     f"direct.dual: slot {slot} lies past the ranges {list(ranges)}")


def in_range(ranges) -> set:
    return {x for a, b in ranges for x in range(int(a), int(b) + 1)}


def direct_records(raw: bytes, dual: dict) -> List[dict]:
    """Region D's records in slot order, each with its global ``warp``."""
    from . import merge
    d = check_dual(dual, len(raw))
    n, w = d["direct_slots"], d["words_per_warp"]
    off = d["direct_off"]
    region = bytes(FILE_HEADER) + raw[off:off + 4 * w * n]
    recs = merge.decode_buffer(region, n, w)
    return [dict(r, warp=slot_warp(k, d["ranges"])) for k, r in enumerate(recs)]


def lifetime_records(raw: bytes, dual: dict, arch: str,
                     ref: Optional[int] = None) -> Tuple[List[dict], dict, List[str]]:
    """-> ``(records, rate, warnings)``: region L's out-of-range records (a non-zero in-range
    slot is named), entry clocks rebuilt and aligned per SM by ``lifetime.align_records``. A
    zero record is a warp that never ran (``exit_id`` 0)."""
    from . import lifetime
    d = check_dual(dual, len(raw))
    off, t = d["lifetime_off"], d["lifetime_slots"]
    region = bytes(FILE_HEADER) + raw[off:off + LIFETIME_BYTES * t]
    every = lifetime.decode(region, t)
    inside = in_range(d["ranges"])
    warnings = []
    stray = [r["warp"] for r in every if r["warp"] in inside and r["exit_id"]]
    if stray:
        warnings.append(
            f"dual capture: {len(stray)} in-range warp(s) (first "
            f"{stray[:4]}) carry a lifetime record in region L; an in-range "
            f"warp's lifetime is its direct record's, so these words were "
            f"not read")
    recs = [r for r in every if r["warp"] not in inside]
    # ``ref``: region D's timer unwrap reference, so both copies share one epoch.
    rate = lifetime.align_records(recs, arch, ref=ref)
    return recs, rate, warnings


def _stats(vals: list) -> Optional[dict]:
    if not vals:
        return None
    from .report import _stats as stats
    return stats(vals)


def attach(doc: dict, recs: List[dict], rate: dict, dual: dict, wpb: int,
           totals: Optional[Dict[int, Optional[int]]] = None,
           direct: Optional[List[dict]] = None,
           warnings: Optional[List[str]] = None) -> dict:
    """Join both copies' lifetimes to the direct document. ``doc["lifetime"]["warps"]``: one
    row per grid warp (copy, fired, SM, ``cycles``), original-copy rows from region L with its
    aligned times, instrumented rows from their own direct record (``totals``). The direct
    per-point numbers stay the instrumented warps' alone; ``summary.dual`` counts each copy's
    warps and compares their spans. ``direct`` names who ran the instrumented copy."""
    d = check_dual(dual)
    inside = in_range(d["ranges"])
    totals = totals or {}
    rows_of = {w.get("warp"): w for w in doc.get("warps") or ()}
    direct = ({r["warp"]: r for r in direct} if direct is not None
              else rows_of)
    rows = []
    life = {r["warp"]: r for r in recs}
    for g in range(d["lifetime_slots"]):
        row = {"warp": g, "cta": g // wpb, "warp_in_cta": g % wpb}
        if g in inside:
            w = direct.get(g)
            fired = bool(w and w.get("exit_id"))
            row.update(copy=COPY_INSTRUMENTED, source="direct", fired=fired,
                       smid=w["smid"] if fired else None,
                       cycles=totals.get(g) if fired else None)
            dr = rows_of.get(g) or {}
            if fired and dr.get("t0_ns") is not None:
                row["t0_ns"] = dr["t0_ns"]
                row["t_exit_ns"] = dr.get("t_exit_ns")
        else:
            r = life.get(g)
            fired = bool(r and r.get("exit_id"))
            row.update(copy=COPY_ORIGINAL, source="lifetime", fired=fired,
                       smid=r["smid"] if fired else None,
                       cycles=((r["clocks"][1] - r["clocks"][0]) & 0xffffffff)
                       if fired else None)
            if fired:
                row["t0_cy"] = r.get("t0_cy")
                if r.get("t0_ns") is not None:
                    row["t0_ns"] = round(r["t0_ns"], 1)
                    row["t_exit_ns"] = round(r["t_exit_ns"], 1)
            else:
                row["why"] = "unfired: its lifetime record is zero"
        rows.append(row)
    for w in doc.get("warps") or ():
        if w.get("warp") in inside:
            w["copy"] = COPY_INSTRUMENTED
    copies = {}
    for name in (COPY_INSTRUMENTED, COPY_ORIGINAL):
        mine = [row for row in rows if row["copy"] == name]
        cyc = [row["cycles"] for row in mine if row["cycles"] is not None]
        copies[name] = {"warps": len(mine),
                        "fired": sum(1 for row in mine if row["fired"]),
                        "cycles": _stats(cyc)}
    ins, org = copies[COPY_INSTRUMENTED], copies[COPY_ORIGINAL]
    ratio = None
    if ins["cycles"] and org["cycles"] and org["cycles"]["med"]:
        ratio = round(ins["cycles"]["med"] / org["cycles"]["med"], 4)
    doc["lifetime"] = {
        "record_layout": {
            "bytes": LIFETIME_BYTES, "offset": d["lifetime_off"],
            "slot": "global warp index (original-copy warps; an "
                    "instrumented warp's slot stays zero)",
            "words": ["clock_end - clock_start", "globaltimer_start",
                      "globaltimer_end",
                      "virtual_smid << 24 | clock_start & 0xffffff"]},
        "direct_layout": {"offset": d["direct_off"], "slots": d["direct_slots"],
                          "words_per_warp": d["words_per_warp"],
                          "ranges": [list(x) for x in d["ranges"]]},
        "clock": rate, "warps": rows}
    doc["summary"]["dual"] = {
        "copies": copies,
        "ranges": [list(x) for x in d["ranges"]],
        # The instrumented warps' median span over the original's, in one launch.
        "span_ratio": ratio,
        "note": (f"{ins['warps']} warp(s) ran the instrumented copy (direct "
                 f"words and the firing log; per-point numbers are theirs); "
                 f"{org['warps']} ran the original with lifetime stamps "
                 f"({org['fired']} fired)")}
    if warnings:
        doc.setdefault("warnings", []).extend(warnings)
    return doc

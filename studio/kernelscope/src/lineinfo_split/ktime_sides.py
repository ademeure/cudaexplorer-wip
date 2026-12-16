"""The per-side split of a ktime summary (LOCALITY_FULL.md at tag archive-tier1-20261129 row L26).

A B200 or B300 has two die sides, and a side-split megakernel whose one side finishes late shows
in ktime only as a long tail. ktime records each warp's ``%smid`` (SR_VIRTUALSMID), so joining it
with the chip's measured sm_side map (smside_cache.py: one byte per SM, bit 7 the side, 0xFF
no SM) splits the warps by side. The map comes from the smside cache, keyed by the chip's UUID:
the run's own sm_side fill names it in ``doc["sm_side"]``, else the run's GPU echo does. With no
map the summary says why in ``sides_why`` and splits nothing, because a guessed side would put
numbers on a side the warp never ran on.
"""
from __future__ import annotations

import copy
import hashlib
import statistics
from typing import Optional, Tuple

_NO_SM = 0xFF
_SIDE_BIT = 0x80

NO_DATA = ("this document was read from a file, not as a stored run of a data dir, so no cached "
           "sm_side map is known to describe its GPU")
NO_UUID = ("the run's GPU reported no uuid for every launch, so no per-chip sm_side map can be "
           "matched to it")
_NO_MAP = ("no sm_side map is cached for this GPU (uuid {uuid}): a run or ktime of a plan with "
           "an sm_side fill ([args] m = {{ fill = \"sm_side\" }}) measures and caches it. A GPU "
           "with one side, such as an H100, never has one")
_NO_SMIDS = "no warp of this capture recorded its %smid"
_NO_PROV = ("this capture records no run provenance (a local or an older capture), so the GPU it "
            "ran on, and the map that describes it, are unknown")
_PARTITION = ("this run ran on a GPU partition ({where}), where %smid is {smid}, not the whole "
              "GPU's physical SM id the sm_side map is indexed by, so no side is assigned")
_FOREIGN = ("the cached sm_side map for this GPU (uuid {uuid}) has no SM at %smid {smids}, which "
            "this capture recorded, so the map does not describe this chip and no side is "
            "assigned")
AXIS = ("cycles from the kernel's first warp entry, on the grid timer (warps[].t0_ns) at "
        "summary.clock_ghz; a warp's life runs from its entry stamp to its last exit stamp, the "
        "rule of summary.total_cycles")


def _partition(prov: dict) -> Optional[str]:
    """Why the run's %smid is not the whole GPU's physical SM id, or None: any provenance block
    that names an ``smid`` frame other than physical, on the run or on any one of its launches."""
    blocks = [prov] + [x for x in (prov.get("launches") or []) if isinstance(x, dict)]
    for b in blocks:
        for key, v in b.items():
            if isinstance(v, dict) and v.get("smid") not in (None, "physical"):
                return _PARTITION.format(where=key, smid=v.get("smid"))
    return None


def side_map(data_dir: Optional[str], doc: dict) -> Tuple[Optional[bytes], Optional[str], str]:
    """``(map, uuid, why)``: the chip's cached sm_side map, or None and why there is none."""
    from .smside_cache import load_cached, SmSideUnavailable
    prov = doc.get("run_provenance")
    if isinstance(prov, dict):
        why = _partition(prov)
        if why is not None:
            return None, None, why
    fill = doc.get("sm_side") if isinstance(doc.get("sm_side"), dict) else {}
    uuid = fill.get("uuid")
    if not uuid:
        if not isinstance(prov, dict) or not prov:
            return None, None, _NO_PROV
        gpu = prov.get("gpu") if isinstance(prov.get("gpu"), dict) else {}
        # a batch whose launches did not all name the chip cannot pin one map on every warp
        uuid = gpu.get("uuid") if prov.get("same_gpu") is True else None
    if not isinstance(uuid, str) or not uuid:
        return None, None, NO_UUID
    if not data_dir:
        return None, uuid, NO_DATA
    try:
        hit = load_cached(data_dir, uuid)
    except SmSideUnavailable as e:
        return None, uuid, str(e)
    if hit is None:
        return None, uuid, _NO_MAP.format(uuid=uuid)
    return hit[0], uuid, ""


def sm_sides(raw: bytes) -> dict:
    """``{SM id: side}`` for every SM the map holds (a byte other than 0xFF), side 1 where bit 7
    is set."""
    return {sm: 1 if b & _SIDE_BIT else 0 for sm, b in enumerate(raw) if b != _NO_SM}


def _stats(vals: list) -> Optional[dict]:
    if not vals:
        return None
    return {"med": statistics.median(vals), "min": min(vals), "max": max(vals)}


def warp_lives(doc: dict) -> list:
    """Each warp's life in cycles, entry stamp to its LAST fired exit stamp, or None: the rule of
    the summary's total_cycles (ktime/report.py). A warp with no exit stamp is not timed, and
    neither is one whose clocks are not relative to its entry."""
    from . import ktime_activity as A
    points = [p for p in doc.get("points") or [] if isinstance(p, dict)]
    plan = A.slot_plan(points)
    entry = next((p for p in points if p.get("kind") == "entry"), None)
    exits = [(plan[p["id"]][1], p) for p in points
             if p.get("kind") == "exit" and p.get("id") in plan]
    warps = A.warps_of(doc)
    if entry is None or entry.get("id") not in plan or not exits:
        return [None] * len(warps)
    e_slot = plan[entry["id"]][1]
    out = []
    for w in warps:
        if w.get("rel_to_entry") is False or not A.fired_at(w, e_slot, entry):
            out.append(None)
            continue
        vals = [A.clock_at(w, slot, pt) for slot, pt in exits]
        vals = [v for v in vals if v is not None]
        out.append(max(vals) if vals else None)
    return out


def _coverage_note(doc: dict, held: int) -> Optional[str]:
    """Said when the capture kept only some of the grid's warps, since the rows cover only those."""
    from .ktime_lens import warp_coverage
    cov = warp_coverage(doc)
    total = cov.get("total")
    if isinstance(total, int) and total > held:
        return (f"the rows cover the {held} warps this capture kept of the grid's {total} "
                f"({cov.get('by') or 'a selection'}), so a side's figures are of those warps only")
    return None


def side_split(doc: dict, raw: bytes, uuid: str = "") -> Tuple[Optional[dict], str]:
    """``(sides, why)``: per side the warps, SMs and timing, and which side finished last.

    The last side is named only when every warp the capture kept ran on a mapped SM and was
    timed on the grid timer; otherwise the counts say which warps were not, and
    ``last_side_why`` says why it is not named.
    """
    from . import ktime_activity as A
    warps = A.warps_of(doc)
    smids = [A.num(w.get("smid")) for w in warps]
    if not any(s is not None for s in smids):
        return None, _NO_SMIDS
    foreign = sorted({int(s) for s in smids if s is not None
                      and not (0 <= s < len(raw) and raw[int(s)] != _NO_SM)})
    if foreign:
        return None, _FOREIGN.format(uuid=uuid, smids=foreign[:8])
    org = A.time_origins(doc)
    lives = warp_lives(doc)
    acc = {side: {"warps": 0, "sms": set(), "life": [], "start": [], "end": []}
           for side in (0, 1)}
    unmapped = untimed = no_clock = 0
    for w, smid, life in zip(warps, smids, lives):
        if smid is None:
            unmapped += 1
            continue
        a = acc[1 if raw[int(smid)] & _SIDE_BIT else 0]
        a["warps"] += 1
        a["sms"].add(int(smid))
        if life is None:
            untimed += 1
            continue
        a["life"].append(life)
        shift = A.shift_of(w, org) if org else None
        if shift is None:
            no_clock += 1
            continue
        a["start"].append(shift)
        a["end"].append(shift + life)
    rows = []
    for side in (0, 1):
        a = acc[side]
        row = {"side": side, "warps": a["warps"], "sms": len(a["sms"]),
               "timed_warps": len(a["life"]), "lifetime_cycles": _stats(a["life"])}
        if a["end"]:
            row.update(start_cycles=min(a["start"]), end_cycles=max(a["end"]),
                       end_median_cycles=statistics.median(a["end"]))
        rows.append(row)
    out = {"rows": rows, "axis": AXIS, "warps_unmapped": unmapped, "warps_untimed": untimed,
           "warps_without_grid_time": no_clock}
    note = _coverage_note(doc, len(warps))
    if note:
        out["coverage_note"] = note
    empty = [r["side"] for r in rows if r["warps"] == 0]
    why = None
    if note:
        why = ("the capture lacks some of the grid's warps (coverage_note), such as the later "
               "CTAs a read-back budget leaves out, and one of those may have finished last on "
               "either side")
    elif empty:
        why = f"side {empty[0]} ran no warp of this capture, so there is no other side to compare"
    elif unmapped:
        why = (f"{unmapped} warp(s) recorded no %smid, so their side is unknown and either side "
               "could have finished last")
    elif untimed:
        why = (f"{untimed} warp(s) have no entry-to-exit life (no exit stamp), so when they "
               "finished is unknown")
    elif not org or no_clock:
        why = ("this capture has no grid timer (time base), and per-SM clocks do not compare "
               "across SMs" if not org else
               f"{no_clock} warp(s) carry no grid time, so their end does not compare across SMs")
    if why is not None:
        out.update(last_side=None, last_by_cycles=None, last_by_pct=None, last_side_why=why)
        return out, ""
    first, last = sorted(rows, key=lambda r: r["end_cycles"])
    span = last["end_cycles"] - min(r["start_cycles"] for r in rows)
    gap = last["end_cycles"] - first["end_cycles"]
    out.update(last_side=last["side"] if gap > 0 else None, last_by_cycles=gap,
               last_by_pct=round(100.0 * gap / span, 2) if span > 0 else None)
    if gap <= 0:
        out["last_side_why"] = "both sides finished on the same cycle"
    return out, ""


def apply(summary: dict, data_dir: Optional[str], doc: dict,
          memo: Optional[dict] = None) -> dict:
    """Add ``sides`` (the split) or ``sides_why`` (why there is none) to a ktime lens summary;
    -> the summary. Every reader of a stored run (ktime, ktime_get, the CLI) adds it alike.

    ``memo``: a dict living exactly as long as this document in the process's doc cache
    (serve/ktime_docs.py doc_memo), so a paged ktime_get splits a capture once. A split read the
    document and the map, so the memo holds one split, under the map's uuid and sha256: another
    map replaces it. Nothing is persisted, so a fix to the split reaches every stored capture,
    and a refusal is never kept, since a map may be cached later."""
    raw, uuid, why = side_map(data_dir, doc)
    if raw is not None:
        key = (uuid, hashlib.sha256(raw).hexdigest())
        split = memo.get(key) if memo is not None else None
        if split is None:
            try:
                split, why = side_split(doc, raw, uuid)
            except Exception as e:  # noqa: BLE001 - a malformed document never fails the reply
                split, why = None, f"the side split could not read this capture: {e}"
            if split is not None and memo is not None:
                memo.clear()                    # the latest map's split only
                memo[key] = split
        if split is not None:
            summary["sides"] = {"uuid": uuid, **copy.deepcopy(split)}
            return summary
    summary["sides_why"] = why
    return summary


def text_line(lens: dict) -> Optional[str]:
    """The lens's sides as one text line (ktime_digest.render_lens), or None without either key."""
    s = lens.get("sides") if isinstance(lens.get("sides"), dict) else None
    if s is None:
        return f"sides: none, because {lens['sides_why']}" if lens.get("sides_why") else None
    parts = []
    for r in s.get("rows") or []:
        end = (f", last end {r['end_cycles']:.0f} cy, median end {r['end_median_cycles']:.0f} cy"
               if r.get("end_cycles") is not None else "")
        parts.append(f"side {r['side']}: {r['warps']} warp(s) on {r['sms']} SM(s){end}")
    if s.get("coverage_note"):
        parts.append(s["coverage_note"])
    if s.get("last_side") is not None:
        parts.append(f"side {s['last_side']} finished last by {s['last_by_cycles']:.0f} cy"
                     + (f" ({s['last_by_pct']}% of the span)" if s.get("last_by_pct") is not None
                        else ""))
    elif s.get("last_side_why"):
        parts.append(f"no side named last: {s['last_side_why']}")
    return "sides: " + "; ".join(parts)

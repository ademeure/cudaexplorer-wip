"""Compact projections of a stored CUDA value trace (``trace@1``) for an agent: the waveform's
lanes x instances matrix, the verdict (hang, NaN/Inf, the frontier) and the block trace's points.

``instances`` ports webui/waveform.js ``instances()`` record for record (tests/test_trace_view.py
runs both; keep the rules in step). Pure functions: serve/trace_ops.py and the CLI's
``trace-get`` print what they return.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .trace import _fmt_val, _sub_label, call_place, calls_not_recorded, normalize_lane_iters

__all__ = ["instances", "parse_intervals", "warps_of", "numeric", "numeric_copy",
           "threads_of", "hang_summary", "nan_inf",
           "summary", "unrecorded_calls", "select", "matrix_text", "instances_json", "points_table",
           "points_text", "FORMATS", "FRONTIER_TOP"]

#: trace_get's formats: a text matrix, instance objects, or trace.to_text's per-thread waveform
FORMATS = ("matrix", "json", "threads")
FRONTIER_TOP = 3
POINTS_MAX = 64
_BAD_TOKENS = ("NaN", "Infinity", "-Infinity", "nan", "inf", "-inf", "+inf")


def _num(v):
    """A JSON value with json_indent.json_sanitize's non-finite tokens as floats (a vector's too)."""
    if isinstance(v, list):
        return [_num(x) for x in v]
    if isinstance(v, str) and v in _BAD_TOKENS:
        return float(v.replace("Infinity", "inf"))
    return v


def _is_bad(v) -> bool:
    v = _num(v)
    if isinstance(v, list):
        return any(_is_bad(x) for x in v)
    return isinstance(v, float) and (v != v or math.isinf(v))


def parse_intervals(text) -> Optional[set]:
    """``"0-7, 16, 24-31"`` -> a set, None for empty or all (waveform.js parseIntervals); a list
    of ints is taken as is. ValueError names a bad piece."""
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        if any(isinstance(v, bool) or not isinstance(v, int) for v in text):
            raise ValueError("a list must hold integers")
        return set(text) or None
    if isinstance(text, bool) or not isinstance(text, (str, int)):
        raise ValueError("expected \"0-7,16\", an integer or a list of integers")
    if isinstance(text, int):
        return {text}
    t = text.strip().lower()
    if not t or t in ("all", "*"):
        return None
    out = set()
    for part in t.split(","):
        p = part.strip()
        if not p:
            continue
        m = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", p)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < lo:
                raise ValueError(f"range {p!r} runs backwards")
            if hi - lo > 1_000_000:
                raise ValueError(f"range {p!r} is too wide")
            out.update(range(lo, hi + 1))
        elif re.fullmatch(r"-?\d+", p):
            out.add(int(p))
        else:
            raise ValueError(f"{p!r} is not a number or a lo-hi range")
    return out or None


def warps_of(t: dict) -> List[int]:
    return sorted({r.get("warp") for r in t.get("records") or []
                   if isinstance(r.get("warp"), int)})


def instances(records: Iterable[dict], warp) -> Tuple[List[dict], List[int]]:
    """One warp's records as dynamic instances in the waveform's order -> ``(list, lanes)``. Each
    is ``{sub_id, iter, occ, seq, seq_end, lanes, waves, seqs}`` plus ``count``, ``elided``,
    ``ckind`` and ``occ_tag`` where they apply; ordered by completion, ties by first record."""
    m: Dict[tuple, dict] = {}
    multi = set()
    lanes = set()
    records = [r for r in records if r.get("warp") == warp]
    # a firing's occurrence is its rank by seq among its lane's firings of one point and iteration, as the
    # diff numbers it (trace.py:_diff_index); a stable sort keeps record order for equal seqs
    groups: Dict[tuple, list] = {}
    for j, r in enumerate(records):
        groups.setdefault((r.get("sub_id"), r.get("iter"), r.get("lane")), []).append(j)
    occ_of: Dict[int, int] = {}
    for g in groups.values():
        for k, j in enumerate(sorted(g, key=lambda j: records[j].get("seq") or 0)):
            occ_of[j] = k
    for j, r in enumerate(records):
        lane = r.get("lane")
        lanes.add(lane)
        sub, it = r.get("sub_id"), r.get("iter")
        occ = occ_of[j]
        if occ > 0:
            multi.add((sub, it))
        key = (sub, it, occ)
        inst = m.get(key)
        seq = r.get("seq")
        if inst is None:
            inst = {"sub_id": sub, "iter": it, "occ": occ, "seq": seq, "seq_end": seq,
                    "lanes": {}, "waves": set(), "seqs": []}
            m[key] = inst
        inst["seq"] = min(inst["seq"], seq)
        inst["seq_end"] = max(inst["seq_end"], seq)
        inst["waves"].add(r["wave"] if r.get("wave") is not None else it)
        inst["lanes"][lane] = r.get("value")
        inst["seqs"].append(seq)
        c = r.get("count")
        if isinstance(c, (int, float)) and not isinstance(c, bool) and c > 1:
            inst["count"] = max(inst.get("count") or 1, c)
        if r.get("elided"):
            inst["elided"] = r["elided"]
        if r.get("kind") in ("run", "head", "tail"):
            inst["ckind"] = r["kind"]
    out = sorted(m.values(), key=lambda i: (i["seq_end"], i["seq"]))
    for inst in out:
        if (inst["sub_id"], inst["iter"]) in multi:
            inst["occ_tag"] = inst["occ"] + 1
    return out, sorted(lanes, key=lambda x: (x is None, x))


# verdicts
def frontier_groups(t: dict) -> List[dict]:
    """Each thread's last record grouped by (warp, sub-expression), biggest group first."""
    sub = {s.get("id"): s for s in t.get("subexprs") or []}
    groups: Dict[tuple, List[int]] = {}
    for fr in t.get("frontier") or []:
        groups.setdefault((fr.get("warp"), fr.get("sub_id")), []).append(fr.get("tid"))
    out = []
    for (warp, sid), tids in groups.items():
        s = sub.get(sid) or {}
        tids = sorted(x for x in tids if isinstance(x, int))
        out.append({"warp": warp, "sub_id": sid, "line": s.get("line"),
                    "text": s.get("text"), "label": _sub_label(s) if s else None,
                    "threads": len(tids),
                    "tids": (f"{tids[0]}-{tids[-1]}" if len(tids) > 1 else
                             str(tids[0]) if tids else "")})
    out.sort(key=lambda g: (-g["threads"], g["warp"] if g["warp"] is not None else -1,
                            g["sub_id"] if isinstance(g["sub_id"], int) else -1))
    return out


def hang_summary(t: dict, top: int = FRONTIER_TOP) -> Optional[dict]:
    """The DEADLOCK / LIVELOCK badge as data, or None when the kernel completed: ``{verdict,
    probe?, timeout_s?, stuck, groups}`` (livelock when the probe buffer moved between watchdog
    reads; ``probe`` when the watchdog's own reading differs)."""
    if not t.get("deadlock"):
        return None
    hang = t.get("hang") if isinstance(t.get("hang"), dict) else {}
    probe = hang.get("verdict")
    out: Dict[str, Any] = {"verdict": "livelock" if probe == "livelock" else "deadlock"}
    if probe and probe != out["verdict"]:
        out["probe"] = probe
    if hang.get("timeout_s") is not None:
        out["timeout_s"] = hang["timeout_s"]
    groups = frontier_groups(t)
    out["stuck"] = groups[:top]
    out["groups"] = len(groups)
    return out


def nan_inf(t: dict) -> Optional[dict]:
    """NaN/Inf in the capture: ``{records, subexprs, first}`` (first by seq), or None."""
    sub = {s.get("id"): s for s in t.get("subexprs") or []}
    bad = [r for r in t.get("records") or [] if _is_bad(r.get("value"))]
    if not bad:
        return None
    r0 = min(bad, key=lambda r: r.get("seq", 0))
    s = sub.get(r0.get("sub_id")) or {}
    return {"records": len(bad), "subexprs": len({r.get("sub_id") for r in bad}),
            "first": {"line": s.get("line"), "text": s.get("text"),
                      "label": _sub_label(s) if s else None,
                      "tid": r0.get("tid"), "iter": r0.get("iter", 0)}}


def unrecorded_calls(t: dict) -> Optional[dict]:
    """The calls that say why they have no record: ``{count, first, why}`` (the first in source order
    and its reason), or None. trace.to_text and explain name the first twenty."""
    calls = calls_not_recorded(t)
    if not calls:
        return None
    return {"count": len(calls), "first": call_place(calls[0]), "why": calls[0]["not_recorded"]}


def summary(t: dict) -> dict:
    """What a trace reply leads with: size, completeness, warps and verdicts."""
    from .trace import partial_reasons
    out = {"kernel": t.get("kernel"), "arch": t.get("arch"), "grid": t.get("grid"),
           "block": t.get("block"), "captured": t.get("captured"), "total": t.get("total"),
           "subexprs": len(t.get("subexprs") or [])}
    ws = warps_of(t)
    out["warps"] = _lane_text(ws)
    out["n_warps"] = len(ws)
    why = partial_reasons(t)
    if why:
        out["partial"] = why
    if t.get("collapsed"):
        out["collapsed"] = True
    h = hang_summary(t)
    if h is not None:
        out["hang"] = h
    bad = nan_inf(t)
    if bad is not None:
        out["nan_inf"] = bad
    calls = unrecorded_calls(t)
    if calls is not None:
        out["calls_not_recorded"] = calls
    if isinstance(t.get("block_trace"), dict):
        out["block_trace"] = {k: t["block_trace"].get(k) for k in ("side", "blocks")}
    return out


# the waveform
def select(t: dict, *, warp=None, lanes=None, lines=None, parts=None,
           iters=None) -> Tuple[List[dict], List[int], List[int], Optional[int]]:
    """One warp's instances passing the filters -> ``(instances, lanes shown, all lanes, warp)``;
    ``warp`` None is the first warp with records; a lane filter needs one shown lane."""
    normalize_lane_iters(t)
    ws = warps_of(t)
    if warp is None:
        warp = ws[0] if ws else None
    sub = {s.get("id"): s for s in t.get("subexprs") or []}
    insts, all_lanes = instances(t.get("records") or [], warp)
    shown = [l for l in all_lanes if lanes is None or l in lanes]
    keep = []
    for i in insts:
        s = sub.get(i["sub_id"]) or {}
        if lines is not None and s.get("line") not in lines:
            continue
        if parts is not None and i["sub_id"] not in parts:
            continue
        if iters is not None and i["iter"] not in iters:
            continue
        if lanes is not None and not any(l in lanes for l in i["lanes"]):
            continue
        keep.append(i)
    return keep, shown, all_lanes, warp


def numeric(r: dict) -> dict:
    """A record with its non-finite token as a float again (as run_trace returns it)."""
    v = r.get("value")
    if (isinstance(v, str) and v in _BAD_TOKENS) or isinstance(v, list):
        return dict(r, value=_num(v))
    return r


def numeric_copy(t: dict) -> dict:
    """A shallow copy whose records read as a capture's (``numeric``)."""
    out = dict(t)
    out["records"] = [numeric(r) for r in t.get("records") or []]
    return out


def threads_of(t: dict, insts: List[dict], lanes: Sequence[int], warp) -> dict:
    """A trace of only ``insts`` on ``lanes``, values numeric (explain._thread_waveform's page)."""
    keep = {q for i in insts for q in i.get("seqs") or ()}
    out = dict(t)
    out["records"] = [numeric(r) for r in t.get("records") or [] if r.get("warp") == warp
                      and r.get("lane") in lanes and r.get("seq") in keep]
    return out


def _cell(v, dtype: str) -> str:
    return _fmt_val(_num(v), dtype)


def _lane_text(lanes: Sequence[int]) -> str:
    out, run = [], []
    for l in lanes:
        if run and isinstance(l, int) and l == run[-1] + 1:
            run.append(l)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [l] if isinstance(l, int) else []
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def _row_label(s: dict, inst: dict) -> str:
    lab = _sub_label(s)
    if inst.get("occ_tag"):
        lab += f"#{inst['occ_tag']}"
    return lab


def matrix_text(t: dict, insts: List[dict], shown: List[int], *, first: int = 0) -> str:
    """The waveform as text, one line an instance: ``= v (n lanes)`` for a uniform row, ``.``
    inactive lane, ``!`` NaN/Inf, ``xN`` collapsed run, ``~N elided`` collapsed loop iterations."""
    sub = {s.get("id"): s for s in t.get("subexprs") or []}
    # a one-firing block trace keeps the last firing: "it0" would mislead
    bt = t.get("block_trace")
    cap = bt.get("capture") if isinstance(bt, dict) else None
    last = isinstance(cap, dict) and str(cap.get("iteration_model") or "") \
        .startswith("last firing")
    lines = [f"# idx line label iter | lanes {_lane_text(shown)}"
             + " ('.' inactive, '!' NaN/Inf, '=' one value on every active lane)"
             + ("; iter 'last' = the last firing per thread (a block trace "
                "keeps one)" if last else "")]
    for k, i in enumerate(insts):
        s = sub.get(i["sub_id"]) or {}
        dtype = s.get("dtype", "")
        vals = [(l, i["lanes"][l]) for l in shown if l in i["lanes"]]
        head = (f"{first + k:>4} L{s.get('line', '?')} {_row_label(s, i)}"
                + (f" [{dtype}]" if dtype else "")
                + (" last" if last and i["iter"] == 0 else f" it{i['iter']}")
                + (f" x{i['count']}" if i.get("count") else "")
                + (f" ({i['ckind']})" if i.get("ckind") else "")
                + (f" ~{i['elided']} elided" if i.get("elided") else "")
                + (f" {len(i['waves'])} waves" if len(i["waves"]) > 1 else ""))
        bad = any(_is_bad(v) for _, v in vals)
        if not vals:
            body = "(no shown lane active)"
        elif len({repr(_num(v)) for _, v in vals}) == 1:
            body = f"= {_cell(vals[0][1], dtype)} ({len(vals)} lanes)"
        else:
            body = " ".join(_cell(i["lanes"][l], dtype) if l in i["lanes"] else "."
                            for l in shown)
        lines.append(f"{head} | {body}" + ("  !" if bad else "")
                     + (f"  `{s.get('text')}`" if s.get("text") and s.get("text") != _sub_label(s)
                        else ""))
    return "\n".join(lines) + "\n"


def instances_json(t: dict, insts: List[dict], shown: List[int]) -> List[dict]:
    """Instances as objects: line, label, text and ``lanes`` (non-finite as string tokens)."""
    from .json_indent import json_sanitize
    sub = {s.get("id"): s for s in t.get("subexprs") or []}
    out = []
    for i in insts:
        s = sub.get(i["sub_id"]) or {}
        row = {"sub_id": i["sub_id"], "line": s.get("line"), "label": _sub_label(s),
               "text": s.get("text"), "iter": i["iter"], "seq": i["seq"],
               "lanes": {str(l): json_sanitize(i["lanes"][l]) for l in shown
                         if l in i["lanes"]}}
        if s.get("dtype"):
            row["dtype"] = s["dtype"]
        for k in ("count", "elided", "ckind", "occ_tag"):
            if i.get(k):
                row[k] = i[k]
        if len(i["waves"]) > 1:
            row["waves"] = len(i["waves"])
        out.append(row)
    return out


# the block-trace points
def _records_of(t: Optional[dict], sub_id) -> Dict[tuple, dict]:
    if not isinstance(t, dict):
        return {}
    return {(r.get("tid"), r.get("iter", 0)): r for r in t.get("records") or [] if r.get("sub_id") == sub_id}


def _brief(vals: List[Any], dtype: str = "") -> str:
    """Several lanes' values briefly: one value, or range and count (NaN/Inf named)."""
    if not vals:
        return "-"
    uniq = {repr(_num(v)) for v in vals}
    if len(uniq) == 1:
        return f"{_cell(vals[0], dtype)} x{len(vals)}"
    bad = sum(1 for v in vals if _is_bad(v))
    nums = [_num(v) for v in vals if not _is_bad(v)
            and isinstance(_num(v), (int, float)) and not isinstance(_num(v), bool)]
    rng = (f"{_cell(min(nums), dtype)}..{_cell(max(nums), dtype)}" if nums
           else f"{len(uniq)} values")
    return f"{rng} ({len(vals)} vals, {len(uniq)} distinct" + (f", {bad} NaN/Inf" if bad else "") + ")"


def points_table(bt_points: Optional[List[dict]], sass: Optional[dict], ref: Optional[dict],
                 cap: int = POINTS_MAX, set_aside=()) -> dict:
    """One row per block-trace point (GAPS.md the reported case): what the ``__sass__`` build and its ``else``
    reference captured -> ``{rows (at most cap), total, shown}``, rows ``{id, label, line, block,
    kind, sass, ref, same}`` with ``same`` the bitwise verdict over pairs both captured (None if
    a side has none). ``set_aside``: the diff's ``overlay.after_exit`` rows, the records it did not
    compare because a lane EXITed (both sides of a block trace share sub_ids); ``after_exit`` counts
    them by lane and firing, a pair held on both sides once."""
    from .trace import comparable, same_value, value_encoding
    subs = bt_points or (sass or {}).get("subexprs") or []
    encodings = (value_encoding(sass), value_encoding(ref))
    held: Dict[Any, set] = {}
    for c in set_aside or ():
        held.setdefault(c.get("sub"), set()).add((c.get("side"), c.get("tid"), c.get("iter", 0)))
    rows = []
    for s in subs:
        sid = s.get("id")
        ra, rb = _records_of(sass, sid), _records_of(ref, sid)
        gone = held.get(sid, ())
        for side, tid, it in gone:
            (ra if side == "a" else rb).pop((tid, it), None)
        va, vb = ({k: r.get("value") for k, r in x.items()} for x in (ra, rb))
        common = set(va) & set(vb)
        # a value an older capture held as one raw word is set aside, as the diff does (trace.comparable)
        pairs = [k for k in common if comparable(ra[k], rb[k], encodings)]
        if pairs:
            same = all(same_value(ra[k], rb[k], encodings) for k in pairs) and set(va) == set(vb)
        else:
            same = None
        dtype = s.get("dtype", "")
        row = {"id": sid, "label": _sub_label(s), "line": s.get("line"),
               "block": s.get("block"),
               "kind": "/".join(str(x) for x in (s.get("trace_kind") or s.get("probe"),
                                                 s.get("phase")) if x),
               "sass": _brief(list(va.values()), dtype),
               "ref": _brief(list(vb.values()), dtype) if ref is not None else None,
               "same": same}
        if gone:
            row["after_exit"] = len({(tid, it) for _, tid, it in gone})
        rows.append(row)
    return {"rows": rows[:cap], "total": len(rows), "shown": min(len(rows), cap)}


def points_text(table: dict) -> str:
    out = ["# id block line label | sass | ref | same"]
    for r in table.get("rows") or []:
        same = {True: "=", False: "DIFF", None: "?"}[r.get("same")]
        out.append(f"{r['id']:>3} b{r.get('block')} L{r.get('line')} {r.get('label')} | "
                   f"{r.get('sass')} | {r.get('ref') if r.get('ref') is not None else '-'}"
                   f" | {same}" + (f" ({r['after_exit']} value(s) set aside at an EXIT, not compared)"
                                   if r.get("after_exit") else ""))
    if table.get("total", 0) > table.get("shown", 0):
        out.append(f"# {table['total'] - table['shown']} more point(s) not shown")
    return "\n".join(out) + "\n"

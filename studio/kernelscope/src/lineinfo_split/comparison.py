"""Cross-version comparison assembly: ``comparison@1``, composing ``match@1``, ``tdiff@1`` and
``matchview@1`` unchanged into the static match plus a symmetric value wave. Source-trace values
reach SASS rows through part attribution and are always ``source-projected`` (context, never an
observed destination register); decoded ``sass_vtrace`` values are ``sass-direct`` and win."""
from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .match import join_trace_parts, match_artifacts
from .versions import _sha, _strict_json, version_descriptor
from .trace import (VALUE_ENCODING, _POINTER_TYPES, _val_bits, comparable, input_identity, partial_reasons,
                    same_value, value_encoding)

SCHEMA = "lineinfo-split/comparison@1"
VALUE_WAVE_SCHEMA = "lineinfo-split/value-wave@1"


def _slim_artifact(art: dict) -> dict:
    parts = []
    for p in (art.get("parts") or []):
        parts.append({
            k: p.get(k) for k in (
                "text", "temp", "op", "dtype", "alias", "start_line",
                "logical_line", "file", "home", "classification",
                "arith", "load", "cast", "cond", "assign", "decl")
            if p.get(k) is not None
        })
    funcs: Dict[str, dict] = {}
    for fn, fdata in (art.get("functions") or {}).items():
        rows: Dict[str, dict] = {}
        for r in (fdata.get("split_insns") or []):
            if "label" in r:
                continue
            rows[str(r["idx"])] = {
                k: r.get(k) for k in (
                    "idx", "addr", "sass", "part", "line", "ctrl", "dests",
                    "srcs", "reads", "writes")
                if r.get(k) is not None
            }
        funcs[fn] = {"rows": rows}
    return {
        "kernel": art.get("kernel"), "arch": art.get("arch"),
        "ptxas_opt": art.get("ptxas_opt"), "parts": parts,
        "functions": funcs,
    }


def _record_coords(r: dict) -> Tuple[int, int, int]:
    tid = int(r.get("tid", 0))
    warp = int(r.get("warp", tid >> 5))
    lane = int(r.get("lane", tid & 31))
    return tid, warp, lane


def _source_series(artifact: dict, trace: Optional[dict], side: str) -> dict:
    if not trace:
        return {
            "series": [], "part_to_series": {}, "pc_to_series": {},
            "coverage": {"mode": "absent", "sass_rows": 0,
                         "sass_rows_with_values": 0, "parts_joined": 0},
            "notes": ["no source trace selected"],
        }
    p2s, notes = join_trace_parts(artifact, trace)
    s2p = {sid: part for part, sid in p2s.items()}
    subs = {int(s["id"]): s for s in (trace.get("subexprs") or [])
            if s.get("id") is not None}
    occ: Dict[Tuple[int, int, int], int] = defaultdict(int)
    inst: Dict[Tuple[int, int, int, int], dict] = {}
    for r in sorted((trace.get("records") or []),
                    key=lambda x: int(x.get("seq", 0))):
        sid = r.get("sub_id")
        if sid not in s2p or "value" not in r:
            continue
        tid, warp, lane = _record_coords(r)
        it = int(r.get("iter", 0))
        okey = (tid, int(sid), it)
        firing = occ[okey]
        occ[okey] += 1
        part = s2p[int(sid)]
        key = (part, warp, it, firing)
        one = inst.get(key)
        if one is None:
            one = {
                "part": part, "warp": warp, "iter": it, "occ": firing,
                "seq": int(r.get("seq", 0)), "lanes": [],
            }
            inst[key] = one
        one["seq"] = min(one["seq"], int(r.get("seq", 0)))
        one["lanes"].append([lane, r.get("value")])
        if r.get("type") is not None:
            one.setdefault("_types", {})[lane] = r["type"]
        if int(r.get("count", 1)) > 1:
            one["count"] = max(int(r.get("count", 1)),
                               int(one.get("count", 1)))
        if r.get("elided"):
            one["elided"] = max(int(r.get("elided", 0)),
                                int(one.get("elided", 0)))
        if r.get("kind") in ("run", "head", "tail"):
            one["collapse_kind"] = r["kind"]

    by_part: Dict[int, List[dict]] = defaultdict(list)
    for one in inst.values():
        one["lanes"].sort(key=lambda x: x[0])
        # the recorded type _same_cell needs: one ``type`` when all lanes agree, else ``types``
        types = one.pop("_types", None)
        if types and len(types) == len(one["lanes"]) \
                and len(set(types.values())) == 1:
            one["type"] = next(iter(types.values()))
        elif types:
            one["types"] = {str(ln): t for ln, t in sorted(types.items())}
        by_part[one["part"]].append(one)
    series, part_to_series = [], {}
    for part in sorted(p2s):
        instances = by_part.get(part, [])
        # a metadata join alone is no observation: an empty series would look value-bearing
        if not instances:
            continue
        sid = p2s[part]
        sx = subs.get(sid, {})
        sid_out = len(series)
        part_to_series[str(part)] = sid_out
        series.append({
            "id": sid_out, "part": part, "sub_id": sid,
            "label": sx.get("alias") or sx.get("temp") or sx.get("text")
            or f"part {part}",
            "text": sx.get("text"), "line": sx.get("line"), "dtype": sx.get("dtype"),
            "provenance": "source-projected", "encoding": "typed-json",
            # its capture's value encoding: a raw word reads by it (trace.same_value, comparable)
            "value_encoding": value_encoding(trace),
            "instances": sorted(instances,
                                key=lambda x: (x["seq"], x["warp"],
                                               x["iter"], x["occ"])),
        })
    nrows = sum(1 for f in (artifact.get("functions") or {}).values()
                for r in (f.get("split_insns") or []) if "label" not in r)
    covered = sum(1 for f in (artifact.get("functions") or {}).values()
                  for r in (f.get("split_insns") or [])
                  if "label" not in r
                  and str(r.get("part")) in part_to_series)
    return {
        "series": series, "part_to_series": part_to_series,
        "pc_to_series": {},
        "coverage": {
            "mode": "source-projected", "sass_rows": nrows,
            "sass_rows_with_values": covered, "parts_joined": len(p2s),
            "parts_observed": len(part_to_series),
            "trace_records": len(trace.get("records") or []),
            "trace_schema": trace.get("schema"),
            "grid": trace.get("grid"), "block": trace.get("block"),
            "deadlock": bool(trace.get("deadlock")),
            "overflow": bool(trace.get("overflow")),
            "collapsed": bool(trace.get("collapsed")),
            # what the capture dropped (trace.partial_reasons): values cover kept records only
            "partial": partial_reasons(trace),
        },
        "notes": list(notes),
    }


def _hex_bits(v: Any, width: int) -> str:
    if isinstance(v, str) and v.startswith("0x"):
        return v.lower()
    try:
        n = int(v)
    except (TypeError, ValueError):
        return str(v)
    digits = max(1, int(width) * 2)
    return "0x" + format(n, f"0{digits}x")


def _direct_sass_series(vtrace: Optional[dict]) -> dict:
    """Decoded sass_vtrace -> row-addressed direct series; lane integers become padded hex
    strings (JavaScript's safe range)."""
    if not vtrace:
        return {"series": [], "pc_to_series": {}, "coverage": {"mode": "absent"}}
    warps = vtrace.get("warps") or {}
    by_pc: Dict[int, List[dict]] = defaultdict(list)
    meta: Dict[int, dict] = {}
    occ: Dict[Tuple[int, int], int] = defaultdict(int)
    for wk, wd in sorted(warps.items(), key=lambda x: int(x[0])):
        warp = int(wk)
        for slot in (wd.get("slots") or []):
            pc = int(slot.get("off", 0))
            okey = (warp, pc)
            firing = occ[okey]
            occ[okey] += 1
            width = int(slot.get("width") or 0)
            mask = int(slot.get("mask") or 0)
            value_class = slot.get("cls")
            if value_class == "none":
                # no destination, but the active mask is exact: active lanes only, never zeros
                lanes = [[lane, True] for lane in range(32)
                         if mask & (1 << lane)]
            else:
                lanes = [[int(lane), _hex_bits(value, width or 4)]
                         for lane, value in sorted(
                             (slot.get("lanes") or {}).items(),
                             key=lambda x: int(x[0]))]
            by_pc[pc].append({
                # iter is the Nth firing (as the source tracer); one SASS slot is one observation
                "warp": warp, "iter": firing, "occ": 0,
                "seq": int(slot.get("step", firing)), "lanes": lanes,
                "active_mask": f"0x{mask:08x}",
            })
            meta[pc] = {
                "sass": slot.get("sass"), "class": value_class,
                "width": width,
            }
    series, pc_to_series = [], {}
    kernel = vtrace.get("kernel")
    producer_pcs = {
        int(p.get("off")) for p in (vtrace.get("producers") or [])
        if isinstance(p, dict) and p.get("off") is not None
    }
    for pc in sorted(by_pc):
        m = meta[pc]
        sid = len(series)
        # addresses are function-relative: the key carries the kernel name
        if isinstance(kernel, str) and kernel:
            pc_to_series[f"{kernel}:{pc}"] = sid
        series.append({
            "id": sid, "pc": pc, "label": m.get("sass") or f"0x{pc:x}",
            "text": m.get("sass"),
            "dtype": "bool" if m.get("class") == "none" else None,
            "value_class": m.get("class"), "width_bytes": m.get("width"),
            "provenance": "sass-direct",
            "encoding": ("active-mask" if m.get("class") == "none"
                         else "raw-bits-hex"),
            "instances": by_pc[pc],
        })
    clamped = bool(vtrace.get("clamped")) or any(
        bool(w.get("clamped")) for w in warps.values())
    return {
        "series": series, "pc_to_series": pc_to_series,
        "pc_in_scope": sorted({
            f"{kernel}:{pc}" for pc in producer_pcs
        }) if isinstance(kernel, str) and kernel else [],
        "direct_kernel": kernel if isinstance(kernel, str) else None,
        "coverage": {
            "mode": "sass-direct",
            "gate_ok": bool(vtrace.get("gate_ok")),
            "clamped": clamped,
            "warps": len(warps),
            "dynamic_events": sum(len(w.get("slots") or [])
                                  for w in warps.values()),
            "static_instructions": len(producer_pcs),
            "static_in_scope": len(producer_pcs),
            "static_dynamically_observed": len(series),
            "static_in_scope_unexecuted": len(
                producer_pcs - set(by_pc)),
            "classes": sorted({s.get("value_class") for s in series
                               if s.get("value_class")}),
            "window": (vtrace.get("instrumentation") or {}).get(
                "window", vtrace.get("window")),
            "only": (vtrace.get("instrumentation") or {}).get(
                "only", vtrace.get("only")),
            "grid": vtrace.get("grid"), "block": vtrace.get("block"),
            "limitations": list(
                (vtrace.get("coverage") or {}).get("limitations") or []),
        },
    }


def _merge_direct(side: dict, direct: dict) -> dict:
    if not direct.get("series"):
        return side
    offset = len(side["series"])
    for s in direct["series"]:
        one = dict(s)
        one["id"] = offset + int(s["id"])
        side["series"].append(one)
    side["pc_to_series"] = {
        pc: offset + int(sid)
        for pc, sid in direct.get("pc_to_series", {}).items()
    }
    side["direct_kernel"] = direct.get("direct_kernel")
    side["pc_in_scope"] = direct.get("pc_in_scope", [])
    side["direct_coverage"] = direct.get("coverage", {})
    return side


def _series_cells(series: dict) -> Dict[Tuple[int, int, int, int], dict]:
    out = {}
    for inst in series.get("instances") or []:
        types = inst.get("types") or {}
        for lane, value in (inst.get("lanes") or []):
            key = (int(inst.get("warp", 0)), int(inst.get("iter", 0)),
                   int(inst.get("occ", 0)), int(lane))
            out[key] = {"value": value, "seq": int(inst.get("seq", 0)),
                        "type": types.get(str(lane), inst.get("type"))}
    return out


def _same_value(a: Any, b: Any, encoding: str) -> bool:
    if encoding == "raw-bits-hex":
        return str(a).lower() == str(b).lower()
    return _val_bits(a) == _val_bits(b)


def _same_cell(a: dict, b: dict, encoding: str, encodings: Tuple[int, int]) -> bool:
    """One value and, where both carry one, one recorded type (``trace.same_value``: an i32 1 is
    not a u32 1); untyped cells compare by value alone. ``encodings`` are the two source traces' value encodings."""
    ta, tb = a.get("type"), b.get("type")
    if ta in _POINTER_TYPES or tb in _POINTER_TYPES:               # a pointer by its space's rule
        return same_value(a, b, encodings)
    return (_same_value(a["value"], b["value"], encoding)
            and (ta is None or tb is None or ta == tb))


def _finite_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return float(int(v))
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, r / math.sqrt(vx * vy)))


def _ranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    out = [0.0] * len(values)
    pos = 0
    while pos < len(order):
        end = pos + 1
        while end < len(order) and values[order[end]] == values[order[pos]]:
            end += 1
        rank = (pos + 1 + end) / 2.0
        for j in range(pos, end):
            out[order[j]] = rank
        pos = end
    return out


def _linear_fit(xs: List[float], ys: List[float]) -> dict:
    pearson = _pearson(xs, ys)
    out = {"pearson": pearson, "spearman": (
        _pearson(_ranks(xs), _ranks(ys)) if len(xs) >= 3 else None)}
    if len(xs) < 2:
        return out
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    if vx <= 0:
        return out
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx
    intercept = my - slope * mx
    residual = sum((y - (slope * x + intercept)) ** 2
                   for x, y in zip(xs, ys))
    vy = sum((y - my) ** 2 for y in ys)
    out.update(slope=slope, intercept=intercept,
               r2=(None if vy <= 0 else max(0.0, 1.0 - residual / vy)))
    return out


def _lane_ranges(lanes: Iterable[int]) -> str:
    vals = sorted(set(int(x) for x in lanes))
    if not vals:
        return ""
    chunks, start, prev = [], vals[0], vals[0]
    for x in vals[1:]:
        if x == prev + 1:
            prev = x
            continue
        chunks.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = x
    chunks.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(chunks)


def series_encodings(a: dict, b: dict) -> Tuple[int, int]:
    """The two series' captures' value encodings; a series without one (direct SASS, or stored before the field) is
    the current one."""
    return (int(a.get("value_encoding", VALUE_ENCODING)), int(b.get("value_encoding", VALUE_ENCODING)))


def _metric(mid: int, a: dict, b: dict) -> dict:
    encodings = series_encodings(a, b)
    ta, tb = _series_cells(a), _series_cells(b)
    ka, kb = set(ta), set(tb)
    # a cell an older capture held as one raw word is set aside, as the diff does
    shared = sorted(ka & kb)
    common = [k for k in shared if comparable(ta[k], tb[k], encodings)]
    encoding = ("raw-bits-hex"
                if a.get("encoding") == b.get("encoding") == "raw-bits-hex"
                else "typed-json")
    diff_keys = [k for k in common if not _same_cell(ta[k], tb[k], encoding, encodings)]
    equal = len(common) - len(diff_keys)
    xs, ys, absd, reld = [], [], [], []
    if encoding == "typed-json":
        for k in common:
            x, y = (_finite_number(ta[k]["value"]),
                    _finite_number(tb[k]["value"]))
            if x is None or y is None:
                continue
            xs.append(x)
            ys.append(y)
            va, vb = ta[k]["value"], tb[k]["value"]
            # an integer differs exactly, from another integer or a float (as a Fraction), since float64
            # rounds it past 2**53
            ints = [isinstance(v, int) for v in (va, vb)]
            d = (float(abs(vb - va)) if all(ints) else float(abs(Fraction(vb) - Fraction(va))) if any(ints)
                 else abs(y - x))
            absd.append(d)
            # by the larger magnitude itself, so two subnormals keep their real share; both
            # zero means no difference
            scale = max(abs(x), abs(y))
            reld.append(d / scale if scale else 0.0)
    fit = _linear_fit(xs, ys)
    pearson = fit.get("pearson")
    bit_agreement = None
    if encoding == "raw-bits-hex" and common:
        agreements = []
        for k in common:
            try:
                av = int(str(ta[k]["value"]), 16)
                bv = int(str(tb[k]["value"]), 16)
                width = max(1, int(a.get("width_bytes") or
                                   b.get("width_bytes") or 8) * 8)
                agreements.append(1.0 - ((av ^ bv).bit_count() / width))
            except (TypeError, ValueError):
                pass
        if agreements:
            bit_agreement = sum(agreements) / len(agreements)
    if not common:
        relation = "no-common-domain"
    elif not diff_keys and ka == kb and len(common) == len(shared):
        relation = "equal"
    elif not diff_keys and ka == kb:
        # every compared cell agrees, but cells set aside were not compared, so the series is not shown equal
        relation = "equal-where-comparable"
    elif not diff_keys:
        relation = "domain-only"
    elif pearson is not None and pearson <= -0.9:
        relation = "anti-correlated"
    elif pearson is not None and pearson >= 0.999:
        relation = "affine"
    elif pearson is not None and pearson >= 0.9:
        relation = "correlated"
    elif pearson is not None and pearson >= 0.5:
        relation = "weak-correlation"
    else:
        relation = "diverged"

    by_lane = []
    lanes = sorted({k[3] for k in ka | kb})
    for lane in lanes:
        lc = [k for k in common if k[3] == lane]
        ld = sum(not _same_cell(ta[k], tb[k], encoding, encodings) for k in lc)
        lx, ly = [], []
        if encoding == "typed-json":
            for k in lc:
                x, y = (_finite_number(ta[k]["value"]),
                        _finite_number(tb[k]["value"]))
                if x is not None and y is not None:
                    lx.append(x)
                    ly.append(y)
        by_lane.append({
            "lane": lane, "common": len(lc), "different": ld,
            "a_only": sum(k[3] == lane for k in ka - kb),
            "b_only": sum(k[3] == lane for k in kb - ka),
            "pearson": _pearson(lx, ly),
        })
    first_candidates = []
    for k in diff_keys:
        a_seq, b_seq = ta[k]["seq"], tb[k]["seq"]
        ordering_side, ordering_seq = (
            ("a", a_seq) if (a_seq, 0) <= (b_seq, 1)
            else ("b", b_seq)
        )
        cell = {
            "kind": "value", "warp": k[0], "iter": k[1],
            "occ": k[2], "lane": k[3],
            "a": ta[k]["value"], "b": tb[k]["value"],
            "a_seq": a_seq, "b_seq": b_seq,
            "ordering_side": ordering_side,
            "ordering_seq": ordering_seq,
        }
        at, bt = ta[k].get("type"), tb[k].get("type")
        if at is not None and bt is not None and at != bt:
            cell["a_type"], cell["b_type"] = at, bt
        first_candidates.append((
            ordering_seq, 0 if ordering_side == "a" else 1, k, cell))
    for k in ka - kb:
        first_candidates.append((
            ta[k]["seq"], 0, k, {
                "kind": "a-only", "warp": k[0], "iter": k[1],
                "occ": k[2], "lane": k[3],
                "a": ta[k]["value"], "b": None,
                "a_seq": ta[k]["seq"], "b_seq": None,
                "ordering_side": "a", "ordering_seq": ta[k]["seq"],
            }))
    for k in kb - ka:
        first_candidates.append((
            tb[k]["seq"], 1, k, {
                "kind": "b-only", "warp": k[0], "iter": k[1],
                "occ": k[2], "lane": k[3],
                "a": None, "b": tb[k]["value"],
                "a_seq": None, "b_seq": tb[k]["seq"],
                "ordering_side": "b", "ordering_seq": tb[k]["seq"],
            }))
    first = min(first_candidates, key=lambda item: item[:3])[3] \
        if first_candidates else None
    if first is not None:
        # where, not only which lane: a headless caller has only first_divergence
        first["metric"] = mid
        for side, sr in (("a", a), ("b", b)):
            first[f"{side}_series"] = sr["id"]
            for key in ("label", "line", "pc"):
                if sr.get(key) is not None:
                    first[f"{side}_{key}"] = sr[key]
    changed_lanes = [x["lane"] for x in by_lane
                     if x["different"] or x["a_only"] or x["b_only"]]
    return {
        "id": mid, "a_series": a["id"], "b_series": b["id"],
        "encoding": encoding, "common": len(common), "equal": equal,
        "different": len(diff_keys), "a_only": len(ka - kb),
        "b_only": len(kb - ka), "relation": relation,
        "pearson": pearson, "spearman": fit.get("spearman"),
        "slope": fit.get("slope"), "intercept": fit.get("intercept"),
        "r2": fit.get("r2"), "bit_agreement": bit_agreement,
        "max_abs": max(absd) if absd else None,
        "mean_abs": (sum(absd) / len(absd)) if absd else None,
        "max_rel": max(reld) if reld else None,
        "changed_lanes": _lane_ranges(changed_lanes),
        "first": first, "lanes": by_lane,
        **({"set_aside": len(shared) - len(common)} if len(shared) > len(common) else {}),
    }


def _rows_by_idx(art: dict, fn: str) -> Dict[int, dict]:
    return {
        int(r["idx"]): r for r in
        ((art.get("functions") or {}).get(fn, {}).get("split_insns") or [])
        if "label" not in r and r.get("idx") is not None
    }


def _series_for_row(side: dict, row: Optional[dict],
                    function: Optional[str]) -> Tuple[Optional[int], str]:
    if not row:
        return None, "unobserved"
    pc = side.get("pc_to_series", {}).get(
        f"{function}:{row.get('addr')}" if function is not None else "")
    if pc is not None:
        return int(pc), "sass-direct"
    part = side.get("part_to_series", {}).get(str(row.get("part")))
    if part is not None:
        return int(part), "source-projected"
    return None, "unobserved"


def _direct_row_state(side: dict, row: Optional[dict],
                      function: Optional[str]) -> str:
    if not row or function is None:
        return "no-row"
    kernel = side.get("direct_kernel")
    if not isinstance(kernel, str) or not kernel:
        return "no-direct-capture"
    if function != kernel:
        return "different-function"
    key = f"{function}:{row.get('addr')}"
    if key in (side.get("pc_to_series") or {}):
        return "dynamically-observed"
    if key in set(side.get("pc_in_scope") or []):
        return "in-scope-unexecuted"
    return "outside-tracer-scope"


def _alignment_provenance(a: str, b: str) -> str:
    if a == b and a != "unobserved":
        return a
    if a == b == "unobserved":
        return "unobserved"
    if a == "unobserved":
        return b + "-one-sided"
    if b == "unobserved":
        return a + "-one-sided"
    return "mixed-provenance"


_SMS_UNREAD = "blocks unread"


def _warp_scope(t: dict) -> str:
    """The warps a trace captured, in words: ``all``, one global index, or a set's blocks and
    warps in each."""
    chosen, warp = t.get("warps"), t.get("warp") or {}
    # a set of one warp is its `selected`, and a set of every warp of the launch is "all"
    if (isinstance(chosen, dict) and "blocks" in chosen
            and 1 < chosen.get("count", 0) != warp.get("total")):
        return f"blocks {chosen['blocks']} in_block {chosen['in_block']}"
    if isinstance(chosen, dict) and "smids" in chosen:
        # a set by SM: the warps are those of the blocks the run found there, whatever order
        # they arrived in; a launch that did not finish read none back (`sms: null`)
        if chosen.get("sms") is None:
            return f"smids {chosen['smids']} in_block {chosen['in_block']} {_SMS_UNREAD}"
        ran = [sorted(s["blocks"]) for s in chosen["sms"]]
        return f"smids {chosen['smids']} in_block {chosen['in_block']} blocks {ran}"
    one = warp.get("selected")
    return "all" if one is None else str(one)


def _same_capture_domain(a: Optional[dict],
                         b: Optional[dict]) -> Tuple[bool, str]:
    if not a or not b:
        return False, "one-sided capture"
    for key in ("grid", "block"):
        av, bv = a.get(key), b.get(key)
        if av is None or bv is None:
            return False, f"{key} is missing"
        if list(av) != list(bv):
            return False, f"{key} differs ({av!r} vs {bv!r})"
    # warp-scoped captures observe different threads: one warp, a set of warps (the trace's
    # `warps`, whose `selected` is None as every warp's is), or all of them
    aw, bw = _warp_scope(a), _warp_scope(b)
    if aw != bw:
        return False, f"warp capture scope differs ({aw} vs {bw})"
    if aw.endswith(_SMS_UNREAD):
        return False, ("a capture by SM did not read back which blocks ran on its SMs, so the two "
                       f"may hold different blocks' warps ({aw})")
    if bool(a.get("cooperative")) != bool(b.get("cooperative")):
        return False, "one capture launched cooperatively and the other did not"
    if (a.get("cluster") or None) != (b.get("cluster") or None):
        return False, f"cluster differs ({a.get('cluster')} vs {b.get('cluster')})"
    if int(a.get("shmem") or 0) != int(b.get("shmem") or 0):
        return False, (f"dynamic shared memory differs "
                       f"({int(a.get('shmem') or 0)} vs "
                       f"{int(b.get('shmem') or 0)} bytes)")
    # the input rule shared with the trace diff and part matcher
    same, why = input_identity(a, b)
    if not same:
        return False, why
    return True, "same grid/block launch domain; " + why


def build_value_wave(art_a: dict, art_b: dict, match: dict,
                     trace_a: Optional[dict] = None,
                     trace_b: Optional[dict] = None,
                     sass_trace_a: Optional[dict] = None,
                     sass_trace_b: Optional[dict] = None) -> dict:
    sa = _merge_direct(_source_series(art_a, trace_a, "a"),
                       _direct_sass_series(sass_trace_a))
    sb = _merge_direct(_source_series(art_b, trace_b, "b"),
                       _direct_sass_series(sass_trace_b))
    a_series = {int(s["id"]): s for s in sa["series"]}
    b_series = {int(s["id"]): s for s in sb["series"]}
    source_domain_ok, source_domain_note = _same_capture_domain(
        trace_a, trace_b)
    direct_domain_ok, direct_domain_note = _same_capture_domain(
        sass_trace_a, sass_trace_b)
    metric_by_pair: Dict[Tuple[int, int], int] = {}
    metrics, alignments = [], []

    def append_alignment(fna: Optional[str], fnb: Optional[str],
                         ra: Dict[int, dict], rb: Dict[int, dict],
                         a_idx: Optional[int], b_idx: Optional[int],
                         tier: str) -> None:
        ar = ra.get(a_idx) if a_idx is not None else None
        br = rb.get(b_idx) if b_idx is not None else None
        asid, aprov = _series_for_row(sa, ar, fna)
        bsid, bprov = _series_for_row(sb, br, fnb)
        a_direct_state = _direct_row_state(sa, ar, fna)
        b_direct_state = _direct_row_state(sb, br, fnb)
        provenance = _alignment_provenance(aprov, bprov)
        metric_id = None
        # raw SASS bits and projected C++ values differ: metrics only within one provenance
        if asid is not None and bsid is not None and aprov == bprov:
            domain_ok = (direct_domain_ok if aprov == "sass-direct"
                         else source_domain_ok)
            if domain_ok:
                key = (asid, bsid)
                metric_id = metric_by_pair.get(key)
                if metric_id is None:
                    metric_id = len(metrics)
                    metric_by_pair[key] = metric_id
                    metrics.append(_metric(metric_id, a_series[asid],
                                           b_series[bsid]))
        else:
            domain_ok = False
        domain_note = (direct_domain_note if aprov == bprov ==
                       "sass-direct" else source_domain_note
                       if aprov == bprov == "source-projected"
                       else "different or one-sided observable provenance")
        alignments.append({
            "function_a": fna, "function_b": fnb,
            "a": a_idx, "b": b_idx,
            "tier": tier, "a_series": asid,
            "b_series": bsid, "metric": metric_id,
            "provenance": provenance,
            "a_provenance": aprov, "b_provenance": bprov,
            "a_direct_state": a_direct_state,
            "b_direct_state": b_direct_state,
            "domain_compatible": domain_ok,
            "domain_note": domain_note,
        })

    matched_functions = match.get("functions") or []
    represented_a = {f.get("a") for f in matched_functions}
    represented_b = {f.get("b") for f in matched_functions}
    for fnm in matched_functions:
        fna, fnb = fnm["a"], fnm["b"]
        ra, rb = _rows_by_idx(art_a, fna), _rows_by_idx(art_b, fnb)

        for p in (fnm.get("insn_pairs") or []):
            append_alignment(fna, fnb, ra, rb, int(p["a"]), int(p["b"]),
                             p.get("tier") or "matched")
        # every static instruction stays addressable, unpaired ones included
        unmatched = fnm.get("unmatched") or {}
        for idx in (unmatched.get("a") or []):
            append_alignment(fna, fnb, ra, rb, int(idx), None, "a-only")
        for idx in (unmatched.get("b") or []):
            append_alignment(fna, fnb, ra, rb, None, int(idx), "b-only")

    # functions without a match@1 peer become one-sided alignments, never dropped
    for fna in sorted(set((art_a.get("functions") or {})) - represented_a):
        ra = _rows_by_idx(art_a, fna)
        for idx in sorted(ra):
            append_alignment(fna, None, ra, {}, idx, None,
                             "a-function-only")
    for fnb in sorted(set((art_b.get("functions") or {})) - represented_b):
        rb = _rows_by_idx(art_b, fnb)
        for idx in sorted(rb):
            append_alignment(None, fnb, {}, rb, None, idx,
                             "b-function-only")

    observed = sum(1 for x in alignments
                   if x["a_series"] is not None or x["b_series"] is not None)
    direct = sum(1 for x in alignments
                 if "sass-direct" in (x["a_provenance"],
                                      x["b_provenance"]))
    direct_pairs = sum(1 for x in alignments
                       if x["provenance"] == "sass-direct")
    projected = sum(1 for x in alignments
                    if "source-projected" in (x["a_provenance"],
                                              x["b_provenance"]))
    mixed = sum(1 for x in alignments
                if x["provenance"] == "mixed-provenance")
    direct_common = any(
        x["provenance"] == "sass-direct"
        and x["metric"] is not None
        and metrics[x["metric"]]["common"] > 0
        for x in alignments)
    projected_common = any(
        x["provenance"] == "source-projected"
        and x["metric"] is not None
        and metrics[x["metric"]]["common"] > 0
        for x in alignments)
    divergent = sum(1 for m in metrics
                    if m["different"] or m["a_only"] or m["b_only"])
    # a series whose every cell was set aside (an older capture's raw words) compared nothing
    compared_series = sum(1 for m in metrics
                          if m["common"] or m["a_only"] or m["b_only"] or not m.get("set_aside"))
    set_aside = sum(m.get("set_aside", 0) for m in metrics)
    firsts = [
        (m["first"]["ordering_seq"],
         0 if m["first"]["ordering_side"] == "a" else 1,
         m["id"], m["first"])
        for m in metrics if m.get("first")
    ]
    global_first = min(firsts)[3] if firsts else None
    mode = ("hybrid" if direct and (projected or mixed) else
            "sass-direct" if direct else
            "source-projected" if projected else "structural-only")
    caveats = []
    if set_aside:
        caveats.append(
            f"{set_aside} value cells were not compared: an older capture held each as one raw word where the "
            "other types it.")
    if projected:
        caveats.append(
            "Values are C++ sub-expression observations projected through "
            "line-info attribution. They are not destination values captured "
            "at every SASS instruction.")
    if direct:
        caveats.append(
            "Direct values are raw destination bits from sass_vtrace. Rows "
            "excluded by tracer coverage or a clamp remain explicitly "
            "unobserved.")
    if mixed:
        caveats.append(
            "Some aligned rows have direct SASS bits on one side and projected "
            "C++ values on the other. Both remain visible, but no cross-domain "
            "numeric verdict or correlation is claimed.")
    if projected and not source_domain_ok and trace_a and trace_b:
        caveats.append(
            "Projected capture launch domains differ or are incomplete: "
            f"{source_domain_note}. Values remain visible, but cross-side "
            "statistics are withheld.")
    if direct and not direct_domain_ok and sass_trace_a and sass_trace_b:
        caveats.append(
            "Direct capture launch domains differ or are incomplete: "
            f"{direct_domain_note}. Values remain visible, but cross-side "
            "statistics are withheld.")
    # a source capture that dropped firings agrees over kept records only, never as identity
    lost_a = partial_reasons(trace_a) if trace_a else []
    lost_b = partial_reasons(trace_b) if trace_b else []
    if projected and trace_a and trace_b and (lost_a or lost_b):
        caveats.append(
            "A source capture is partial ("
            + "; ".join(f"{side}: {why}" for side, lost
                        in (("A", lost_a), ("B", lost_b)) for why in lost)
            + "). Projected values cover the kept records only, so their "
            "cross-side statistics are exploratory, not an identity verdict.")
    comparable = {"status": "structural-only", "trusted": False}
    if direct:
        ac = sa.get("direct_coverage") or {}
        bc = sb.get("direct_coverage") or {}
        gates = bool(ac.get("gate_ok")) and bool(bc.get("gate_ok"))
        complete = not ac.get("clamped") and not bc.get("clamped")
        trusted = gates and complete and direct_common and direct_domain_ok
        comparable = {
            "status": (("hybrid-comparable" if mode == "hybrid"
                        else "comparable") if trusted else
                       "invalid-fidelity" if not gates else
                       "partial-clamped" if not complete else
                       "incompatible-launch-domain"
                       if not direct_domain_ok else
                       "no-shared-direct-domain"),
            "trusted": trusted, "a_gate_ok": bool(ac.get("gate_ok")),
            "b_gate_ok": bool(bc.get("gate_ok")),
            "a_clamped": bool(ac.get("clamped")),
            "b_clamped": bool(bc.get("clamped")),
            "launch_domain_compatible": direct_domain_ok,
            "launch_domain_note": direct_domain_note,
        }
        if not trusted:
            caveats.append(
                "Direct SASS metrics are exploratory because a fidelity gate "
                "failed, a capture was clamped, or the two sides have no "
                "shared directly observed row domain; they are not an "
                "identity verdict.")
    elif projected:
        both = bool(trace_a and trace_b)
        complete = not (lost_a or lost_b)
        trusted = both and complete and source_domain_ok and projected_common
        comparable = {
            "status": ("comparable-projected" if trusted else
                       "one-sided" if not both else
                       "partial-capture" if not complete else
                       "incompatible-launch-domain"
                       if not source_domain_ok else
                       "no-shared-projected-domain"),
            "trusted": trusted,
            "a_partial": bool(lost_a), "b_partial": bool(lost_b),
            "launch_domain_compatible": source_domain_ok,
            "launch_domain_note": source_domain_note,
        }
    return {
        "schema": VALUE_WAVE_SCHEMA,
        "provenance": {
            "mode": mode,
            "label": ("direct SASS plus projected C++ values"
                      if mode == "hybrid"
                      else "direct SASS destination values"
                      if mode == "sass-direct"
                      else "C++ sub-expression values projected onto SASS"
                      if mode == "source-projected"
                      else "no value capture"),
            "caveats": caveats,
            "comparability": comparable,
            # each observable's own cross-side check; `comparability` speaks for the primary one
            "launch_domains": {
                "source-projected": {"compatible": source_domain_ok,
                                     "note": source_domain_note},
                "sass-direct": {"compatible": direct_domain_ok,
                                "note": direct_domain_note},
            },
        },
        "sides": {"a": sa, "b": sb},
        "metrics": metrics, "alignments": alignments,
        "summary": {
            "mode": mode, "aligned_rows": len(alignments),
            "rows_with_values": observed, "rows_direct": direct,
            "rows_direct_pairs": direct_pairs,
            "rows_projected": projected, "rows_mixed_provenance": mixed,
            "rows_unobserved": len(alignments) - observed,
            "series_compared": compared_series,
            "series_diverged": divergent,
            "cells_common": sum(m["common"] for m in metrics),
            "cells_different": sum(m["different"] for m in metrics),
            "cells_a_only": sum(m["a_only"] for m in metrics),
            "cells_b_only": sum(m["b_only"] for m in metrics),
            **({"cells_set_aside": set_aside} if set_aside else {}),
            "first_divergence": global_first,
            "first_ordering": (
                "minimum available per-side observed sequence (A wins an exact "
                "tie); cross-side/cross-warp sequence order is observational, "
                "not a stable causal total order"),
            "comparability": comparable,
        },
    }


def build_comparison(art_a: dict, art_b: dict, *,
                     reference: Optional[dict] = None,
                     candidate: Optional[dict] = None,
                     trace_a: Optional[dict] = None,
                     trace_b: Optional[dict] = None,
                     sass_trace_a: Optional[dict] = None,
                     sass_trace_b: Optional[dict] = None,
                     name: Optional[str] = None,
                     notes: Optional[List[str]] = None) -> dict:
    """Compose a self-contained comparison artifact; top-level ``a``/``b``/``match`` mirror
    ``matchview@1``, new consumers read ``reference``/``candidate`` and ``value_wave``."""
    from rsi_core.distribution import advanced_refusal
    inputs = art_a, art_b, trace_a, trace_b, sass_trace_a, sass_trace_b
    if why := advanced_refusal(*(part.get("arch") for part in inputs if part)):
        raise ValueError(why)
    match = match_artifacts(art_a, art_b, trace_a=trace_a, trace_b=trace_b)
    ref = reference or version_descriptor(
        art_a, artifact_file="<memory:a>", label=art_a.get("kernel"))
    cur = candidate or version_descriptor(
        art_b, artifact_file="<memory:b>", label=art_b.get("kernel"))
    wave = build_value_wave(art_a, art_b, match, trace_a, trace_b,
                            sass_trace_a, sass_trace_b)
    identity = {
        "reference": ref.get("id"), "candidate": cur.get("id"),
        "reference_artifact": ref.get("hashes", {}).get("artifact_sha256"),
        "candidate_artifact": cur.get("hashes", {}).get("artifact_sha256"),
        "traces": {
            "a": _sha(trace_a) if trace_a else None,
            "b": _sha(trace_b) if trace_b else None,
            "sass_a": _sha(sass_trace_a) if sass_trace_a else None,
            "sass_b": _sha(sass_trace_b) if sass_trace_b else None,
        },
    }
    cid = "cmp_" + _sha(identity)[:24]
    return {
        "schema": SCHEMA, "id": cid,
        "name": name or f"{ref.get('label')} vs {cur.get('label')}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arch": art_a.get("arch") or art_b.get("arch"),
        "reference": ref, "candidate": cur,
        "a": _slim_artifact(art_a), "b": _slim_artifact(art_b),
        "match": match, "value_wave": wave,
        "has_values": bool(wave["summary"]["rows_with_values"]),
        "view_notes": list(notes or []),
    }


def comparison_filename(reference: dict, candidate: dict,
                        comparison_id: Optional[str] = None) -> str:
    def safe(x: str) -> str:
        x = re.sub(r"[^A-Za-z0-9_.-]+", "_", x or "version").strip("_.")
        return x or "version"
    a = safe(reference.get("label") or reference.get("id", "reference"))
    b = safe(candidate.get("label") or candidate.get("id", "candidate"))
    suffix = _sha([reference.get("id"), candidate.get("id"),
                   comparison_id])[:10]
    return f"{a}__vs__{b}.{suffix}.comparison.json"


# text projection
def _metric_brief(m: Optional[dict]) -> str:
    if not m:
        return "-"
    out = f"{m.get('relation')} {m.get('different', 0)}/{m.get('common', 0)} differ"
    if m.get("set_aside"):
        out += f" ({m['set_aside']} set aside, not compared)"
    if m.get("a_only") or m.get("b_only"):
        out += f" +{m.get('a_only', 0)}A/+{m.get('b_only', 0)}B"
    mx = m.get("max_abs")
    if mx is not None and m.get("different"):
        out += f" max|d| {mx:.3g}" if isinstance(mx, (int, float)) else f" max|d| {mx}"
    if m.get("changed_lanes") and m.get("different"):
        out += f" lanes {m['changed_lanes']}"
    return out


def comparison_rows(view: dict, changed_only: bool = True) -> List[dict]:
    """The aligned rows (value_wave.alignments) with both SASS texts and the value metric, in
    view order; ``changed_only`` keeps rows whose text differs, one side lacks, or values differ."""
    wave = view.get("value_wave") or {}
    metrics = wave.get("metrics") or []
    fa = ((view.get("a") or {}).get("functions") or {})
    fb = ((view.get("b") or {}).get("functions") or {})
    out = []
    for i, al in enumerate(wave.get("alignments") or []):
        ra = ((fa.get(al.get("function_a")) or {}).get("rows") or {}).get(str(al.get("a"))) \
            if al.get("a") is not None else None
        rb = ((fb.get(al.get("function_b")) or {}).get("rows") or {}).get(str(al.get("b"))) \
            if al.get("b") is not None else None
        m = metrics[al["metric"]] if isinstance(al.get("metric"), int) \
            and 0 <= al["metric"] < len(metrics) else None
        a_sass = (ra or {}).get("sass")
        b_sass = (rb or {}).get("sass")
        values_changed = bool(m and (m.get("different") or m.get("a_only") or m.get("b_only")))
        text_changed = ra is None or rb is None or (a_sass or "").strip() != (b_sass or "").strip()
        if changed_only and not (values_changed or text_changed):
            continue
        out.append({"row": i, "function_a": al.get("function_a"),
                    "function_b": al.get("function_b"), "a": al.get("a"), "b": al.get("b"),
                    "tier": al.get("tier"), "a_sass": a_sass, "b_sass": b_sass,
                    "a_line": (ra or {}).get("line"), "b_line": (rb or {}).get("line"),
                    "provenance": al.get("provenance"), "metric": m,
                    "text_changed": text_changed, "values_changed": values_changed})
    return out


def comparison_head(view: dict) -> dict:
    """The two versions, the value wave's summary and comparability, and its caveats."""
    wave = view.get("value_wave") or {}
    s = dict(wave.get("summary") or {})
    return {"comparison_id": view.get("id"), "name": view.get("name"),
            "arch": view.get("arch"),
            "reference": (view.get("reference") or {}).get("id"),
            "candidate": (view.get("candidate") or {}).get("id"),
            "summary": _strict_json(s),
            "caveats": (wave.get("provenance") or {}).get("caveats") or [],
            "notes": view.get("view_notes") or [],
            "functions": [{"a": f.get("a"), "b": f.get("b"),
                           "stats": {k: (f.get("stats") or {}).get(k)
                                     for k in ("pct_a", "pct_b", "unmatched_a",
                                               "unmatched_b")}}
                          for f in (view.get("match") or {}).get("functions") or []]}


def comparison_text(rows: List[dict]) -> str:
    """One line per row: both rows and SASS, the match tier and the value metric, with a function
    header when the pair changes."""
    out, fn = [], None
    for r in rows:
        pair = (r.get("function_a"), r.get("function_b"))
        if pair != fn:
            fn = pair
            out.append(f"## {pair[0] or '-'} vs {pair[1] or '-'}")
            out.append("# row  a  b  tier | A sass | B sass | values")
        a = "-" if r.get("a") is None else r["a"]
        b = "-" if r.get("b") is None else r["b"]
        out.append(f"{r['row']:>5} {a:>4} {b:>4} {r.get('tier') or '-'} | "
                   f"{r.get('a_sass') or '-'} | {r.get('b_sass') or '-'} | "
                   f"{_metric_brief(r.get('metric'))}")
    return "\n".join(out) + ("\n" if out else "")


def comparison_series(view: dict) -> List[dict]:
    """Every series of both sides (``correlate`` anchors or candidates): id, provenance, source
    line or SASS pc, and instance count."""
    out = []
    sides = (view.get("value_wave") or {}).get("sides") or {}
    for side in ("a", "b"):
        for s in (sides.get(side) or {}).get("series") or []:
            out.append({"side": side, "series": s.get("id"),
                        "provenance": s.get("provenance"), "line": s.get("line"),
                        "pc": s.get("pc"), "label": s.get("label"),
                        "instances": len(s.get("instances") or [])})
    return out


def series_text(rows: List[dict]) -> str:
    out = ["# side series provenance where instances label"]
    for r in rows:
        where = (f"L{r['line']}" if r.get("line") is not None else
                 f"0x{r['pc']:x}" if isinstance(r.get("pc"), int) else "-")
        out.append(f"{r['side']} {r['series']} {r.get('provenance') or '-'} {where} "
                   f"{r['instances']} {r.get('label') or ''}")
    return "\n".join(out) + "\n"

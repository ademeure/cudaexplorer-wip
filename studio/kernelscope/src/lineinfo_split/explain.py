"""Self-contained value-trace debug bundles (docs/EXPLAIN.md).

Reuse trace/diff and clean-split dependency graphs. Validate split/trace ID
alignment before showing a chain; omit it with a caveat when alignment fails.
Comparison walks the kernel under test and labels reference counterparts."""
from __future__ import annotations

import difflib
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from . import sasstext
from .trace import (run_trace, diff_traces, calls_not_recorded, calls_not_recorded_lines, comparable,
                    same_value, value_encoding, _is_bad)

_IDENT = re.compile(r"[A-Za-z_]\w*")
_SASS_TOK = re.compile(r"[^\s,]+")

# Float dtypes render `4` as `4.0`; `i + 2 = 4` is ambiguous without a dtype.
_FLOAT_DTYPES = {"float", "double", "long double", "__half", "half", "f32", "f64", "f16"}


def _fmt_scalar(v, dtype: str = "") -> str:
    """A traced value with the web UI's non-finite tokens and a decimal point on every float.
    Owned here, not in ``trace``, so the bundle's rendering stays stable."""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v == float("inf"):
            return "inf"
        if v == float("-inf"):
            return "-inf"
        s = repr(v)
        return s if ("." in s or "e" in s or "E" in s) else s + ".0"
    if isinstance(v, int) and dtype in _FLOAT_DTYPES:
        return _fmt_scalar(float(v))
    return str(v)


def _read_idents(text: str) -> List[str]:
    """Identifiers read in ``text``, excluding `.`/`->` members (`threadIdx.x` reads no `x`)."""
    out: List[str] = []
    t = text or ""
    for m in _IDENT.finditer(t):
        j = m.start() - 1
        while j >= 0 and t[j].isspace():
            j -= 1
        if j >= 0 and t[j] == ".":
            continue
        if j >= 1 and t[j] == ">" and t[j - 1] == "-":
            continue
        out.append(m.group())
    return out

# Per-(warp, sub_expr) device recording cap: a spin loop ends in a clean DEADLOCK at the
# timeout instead of a capacity overflow.
_DEVICE_ITER_CAP = 256


def _arch_num(arch: str) -> int:
    """__CUDA_ARCH__ for ``sm_NN``; a digitless arch raises rather than impersonate sm_89."""
    digits = "".join(c for c in arch if c.isdigit())
    if not digits:
        raise ValueError(f"cannot derive __CUDA_ARCH__ from arch {arch!r}")
    return int(digits) * 10


def _includes(path: str) -> List[str]:
    return [os.path.dirname(os.path.abspath(path))]


def _clean_split(source_path: str, arch: str, includes: List[str], builtins: bool = False,
                 whole: bool = False):
    """Non-instrument split of the same source -> (parts with deps, split source): without the
    probe wrappers compute_part_deps sees faithful text. Part order matches the trace's split.
    ``builtins`` splits builtin reads (``threadIdx.x``) out, as a serve's build does; ``whole``
    keeps every statement whole, as a verbatim build (verify "off") does."""
    from .splitter import split_source
    from .regmap import compute_part_deps

    def split(disable=None):
        return split_source(source_path, arch=_arch_num(arch), extra_includes=includes,
                            comments=True, instrument=False, split_builtin_reads=builtins,
                            disable=disable)
    res = split()
    if whole:
        res = split(disable=set(range(res.num_targets)))
    parts = [p.to_dict() for p in res.parts]
    compute_part_deps(parts, res.output_src)
    return parts, res.output_src


def _aligned_split(source_path: str, arch: str, includes: List[str], subexprs: List[dict]):
    """The clean split whose parts the trace's sub-expressions align with 1:1 -> (parts, split
    source, part -> sub_id, sub_id -> part), the maps None when none aligns. A trace instruments
    the plain split, its builtin reads split or not as its build split them, and a trace of a
    verbatim build (verify "off") from before it did kept every statement whole, the build's own
    parts (serve/run/trace.py:trace_split_replay)."""
    first = None
    for kw in ({}, {"builtins": True}, {"whole": True}):
        parts, split_src = _clean_split(source_path, arch, includes, **kw)
        part_to_sid, sid_to_part = _sid_maps(parts, subexprs)
        if part_to_sid is not None:
            return parts, split_src, part_to_sid, sid_to_part
        first = first or (parts, split_src, None, None)
    return first


def _sid_maps(parts: List[dict], subexprs: List[dict]):
    """Clean-split part index <-> trace sub_id, skipping instrument-only probes; (None, None)
    when they do not align 1:1 (the chain is then dropped with a caveat)."""
    real = [s for s in subexprs if not s.get("probe")]
    if len(parts) != len(real):
        return None, None
    part_to_sid: Dict[int, int] = {}
    for i, (p, s) in enumerate(zip(parts, real)):
        if (p.get("start_line") != s.get("line")
                or (p.get("text") or "") != (s.get("text") or "")
                or bool(p.get("cond")) != bool(s.get("cond"))
                or bool(p.get("assign")) != bool(s.get("assign"))):
            return None, None
        part_to_sid[i] = s["id"]
    return part_to_sid, {v: k for k, v in part_to_sid.items()}


def _sid_to_art_part(art: Optional[dict], trace: Optional[dict]
                     ) -> Optional[Dict[int, int]]:
    """trace sub_id -> artifact part index, or None. The two sides usually split builtin reads
    differently (docs/FINDINGS.md §4g), so the fallback is ``match.join_trace_parts``. A trace
    and an artifact of two build modes join nothing (match.mode_switch), and a trace of a
    verbatim build joins its statements only by source range, never part by part."""
    if not art or not trace:
        return None
    from .match import join_trace_parts, mode_switch
    if mode_switch(art, trace):
        return None
    if not trace.get("verbatim"):
        _, sid_to_part = _sid_maps(art.get("parts") or [], trace.get("subexprs") or [])
        if sid_to_part is not None:
            return sid_to_part
    try:
        p2s, _notes = join_trace_parts(art, trace)
    except Exception:                                       # pragma: no cover
        return None
    return {sid: part for part, sid in p2s.items()} or None


def _rec_iters(trace: dict, sid_to_part: Optional[Dict[int, int]] = None
               ) -> Dict[Tuple[int, int], List[Tuple[int, dict]]]:
    """(tid, key) -> [(iter, rec)] sorted by iter. ``key`` is the clean-split part index when
    ``sid_to_part`` is given (probe records dropped), else the raw sub_id."""
    d: Dict[Tuple[int, int], List[Tuple[int, dict]]] = {}
    for r in trace["records"]:
        sid = r["sub_id"]
        key = sid if sid_to_part is None else sid_to_part.get(sid)
        if key is None:
            continue
        d.setdefault((r["tid"], key), []).append((r.get("iter", 0), r))
    for v in d.values():
        v.sort(key=lambda t: t[0])
    return d


def _rec_at(iters: Dict[Tuple[int, int], List[Tuple[int, dict]]],
            tid: int, key: Optional[int], it: int) -> Tuple[Optional[dict], Optional[int]]:
    """(rec, used_iter) at the largest captured iteration <= ``it``, else the earliest one;
    (None, None) only when nothing was captured."""
    if key is None:
        return None, None
    lst = iters.get((tid, key))
    if not lst:
        return None, None
    best: Optional[Tuple[int, dict]] = None
    for i, r in lst:
        if i <= it:
            best = (i, r)
        else:
            break
    if best is None:
        best = lst[0]
    return best[1], best[0]


def _line_numbered(src: str) -> str:
    lines = src.splitlines()
    w = len(str(len(lines)))
    return "\n".join(f"{i + 1:>{w}} | {ln}" for i, ln in enumerate(lines))


def _param_names(source_path: str, kernel: str, includes: List[str]) -> List[str]:
    try:
        from .trace import _kernel_params
        params = _kernel_params(source_path, kernel, includes)
    except Exception:
        params = None
    return [nm for (_t, nm) in (params or []) if nm]


def _params_read(text: str, param_names: List[str]) -> List[str]:
    """Kernel params read by this expression (launch constants, identical in both runs)."""
    return [nm for nm in dict.fromkeys(_read_idents(text)) if nm in param_names]


def _dependency_chain(parts, root_part, tid, it, a_iters, param_names,
                      max_depth, max_nodes, comparison=None, why_unrecorded=None, why_in_a=None):
    """Bounded FIFO discovery, first parent wins. Values use the nearest captured iteration
    <= it; diff traversal follows B, with exact and edited A counterparts kept distinct.
    ``why_unrecorded``: part -> why its call has no record (trace.calls_not_recorded), of the trace
    whose dataflow is walked; any other part without a value is an alias. ``why_in_a``: the same of
    a diff's A, by its sub_ids."""
    order, seen = [], set()
    parent_of = {root_part: None}
    stack = [(root_part, 0)]
    while stack and len(order) < max_nodes:
        sub, depth = stack.pop(0)
        if sub in seen or sub < 0 or sub >= len(parts):
            continue
        seen.add(sub)
        p = parts[sub]
        changed, method, b_val, b_used = False, "none", None, None
        if comparison is None:
            arec, a_used = _rec_at(a_iters, tid, sub, it)
            status = "alias" if arec is None else "value"
        else:
            part_to_sid, b_iters, b2a, edited, unmatched, encodings = comparison
            b_sid = part_to_sid.get(sub)
            brec, b_used = _rec_at(b_iters, tid, sub, it)
            b_val = brec["value"] if brec else None
            changed = b_sid is not None and b_sid in unmatched
            if b_sid is not None and b_sid in b2a:
                a_sub, method = b2a[b_sid], "matched"
            elif b_sid is not None and b_sid in edited:
                a_sub, method = edited[b_sid], "edited"
            else:
                a_sub = None
            arec, a_used = _rec_at(a_iters, tid, a_sub, it)
            if arec is None and brec is None:
                status = "alias"
            elif arec is not None and brec is not None:
                status = ("recoded" if not comparable(arec, brec, encodings)
                          else "match" if same_value(arec, brec, encodings) else "differs")
            elif brec is not None and (changed or a_sub is None):
                status = "changed"
            else:
                status = "b-only" if brec is not None else "a-only"
        why = ((why_unrecorded or {}).get(sub) if status in ("alias", "a-only")
               else (why_in_a or {}).get(a_sub) if status == "b-only" else None)
        if why and status == "alias":
            status = "unrecorded"
        order.append({
            "sub": sub, "parent": parent_of.get(sub), "depth": depth,
            "op": p.get("op"), "temp": p.get("temp"), "text": p.get("text"),
            "line": p.get("start_line"), "dtype": p.get("dtype"),
            "a_value": arec["value"] if arec else None, "b_value": b_val,
            "a_iter": a_used, "b_iter": b_used, "status": status,
            "changed": changed, "b_method": method, **({"not_recorded": why} if why else {}),
            "params": _params_read(p.get("text") or "", param_names),
        })
        if depth < max_depth:
            for child in p.get("reads", []):
                if child not in seen and child not in parent_of:
                    parent_of[child] = sub
                    stack.append((child, depth + 1))
    return order


def _dep_chain(parts: List[dict], root_part: int,
               tid: int, it: int, a_iters, param_names: List[str],
               max_depth: int = 6, max_nodes: int = 40, *,
               why_unrecorded: Optional[Dict[int, str]] = None) -> List[dict]:
    """Single-run values and parameter leaves; uncaptured aliases are traversed."""
    return _dependency_chain(parts, root_part, tid, it, a_iters, param_names,
                             max_depth, max_nodes, why_unrecorded=why_unrecorded)


def _dep_chain_diff(b_parts: List[dict], b_part_to_sid: Dict[int, int], root_part: int,
                    tid: int, it: int, a_iters, b_iters,
                    b2a: Dict[int, int], b2a_edited: Dict[int, int],
                    unmatched_b, param_names: List[str],
                    max_depth: int = 6, max_nodes: int = 40, *,
                    encodings: Tuple[int, int],
                    why_unrecorded: Optional[Dict[int, str]] = None,
                    why_in_a: Optional[Dict[int, str]] = None) -> List[dict]:
    """B's dependency graph with exact/edited A counterparts and value verdicts; ``encodings`` are A's and B's
    captures' (trace.value_encoding)."""
    return _dependency_chain(b_parts, root_part, tid, it, a_iters, param_names,
                             max_depth, max_nodes,
                             (b_part_to_sid, b_iters, b2a, b2a_edited, unmatched_b, encodings),
                             why_unrecorded, why_in_a)


def _why_unrecorded(trace: dict, sid_to_part: Dict[int, int]) -> Dict[int, str]:
    """part -> why its call has no record in ``trace`` (_dependency_chain)."""
    return {sid_to_part[s["id"]]: s["not_recorded"] for s in calls_not_recorded(trace)
            if s["id"] in sid_to_part}


def _tree_walk(chain: List[dict]) -> Tuple[List[dict], Dict[int, int]]:
    """BFS chain -> DFS pre-order by actual parent, so sibling subtrees never interleave."""
    by_sub = {n["sub"]: n for n in chain}
    children: Dict[int, List[dict]] = {}
    roots: List[dict] = []
    for n in chain:
        par = n.get("parent")
        if par is None or par not in by_sub:
            roots.append(n)
        else:
            children.setdefault(par, []).append(n)
    ordered: List[dict] = []
    depth_by_sub: Dict[int, int] = {}

    def visit(n: dict, d: int) -> None:
        depth_by_sub[n["sub"]] = d
        ordered.append(n)
        for c in children.get(n["sub"], []):
            visit(c, d + 1)

    for r in roots:
        visit(r, 0)
    return ordered, depth_by_sub


def _chain_lines(chain: List[dict], diff: bool, it: int = 0) -> List[str]:
    """The chain as an indented outline; values carry their dtype and, when captured at an
    earlier loop iteration, that iteration."""
    tag = {"differs": "DIFFERS", "match": "match", "changed": "CHANGED (edited)", "recoded": "not compared",
           "alias": "alias", "a-only": "A-only", "b-only": "B-only", "value": ""}
    ordered, depth_by_sub = _tree_walk(chain)
    out: List[str] = []
    for node in ordered:
        ind = "  " * depth_by_sub[node["sub"]]
        label = (node["temp"] or node.get("op") or "?")
        expr = f"`{node['text']}`"
        dt = node.get("dtype") or ""
        loc = f"line {node['line']}" + (f", {dt}" if dt else "")

        def _prov(used, side):
            # An earlier-iteration value is real: label it. ``it`` may be 0, hence `is not None`.
            if used is not None and it is not None and used != it:
                return f"  [{side}value from iter {used}, last captured]"
            return ""

        if node["status"] == "alias":
            body = (f"{label} = {expr}  (line {node['line']}, alias — value lives in "
                    f"its inputs below)")
        elif node["status"] == "unrecorded":
            body = (f"{label} = `{' '.join(node['text'].split())}`  (line {node['line']}) is not "
                    f"recorded: {node['not_recorded']}")
        elif diff:
            av = (_fmt_scalar(node["a_value"], dt) + _prov(node.get("a_iter"), "A ")
                  if node["a_value"] is not None else "-")
            bv = (_fmt_scalar(node["b_value"], dt) + _prov(node.get("b_iter"), "B ")
                  if node["b_value"] is not None else "-")
            note = ""
            if node["status"] == "recoded":
                note = "   [the older capture held this as one raw word, so it is not compared]"
            elif node["status"] == "changed":
                note = ("   [no reference counterpart — added/changed in the kernel "
                        "under test; prime suspect]")
            elif node["changed"] and node["b_method"] == "edited":
                note = ("   [text changed in the kernel under test; reference "
                        "counterpart aligned by (line, operator); prime suspect]")
            elif node.get("not_recorded"):
                side = "kernel under test" if node["status"] == "a-only" else "reference"
                note = f"   [the {side} has no record: {node['not_recorded']}]"
            body = f"{tag[node['status']]:16} {label:4} = {expr}  ({loc})   A={av}  B={bv}{note}"
        else:
            av = _fmt_scalar(node["a_value"], dt) if node["a_value"] is not None else "-"
            body = f"{label:4} = {expr}  ({loc})   = {av}{_prov(node.get('a_iter'), '')}"
        out.append(f"{ind}- {body}")
        if node["params"]:
            out.append(f"{ind}    · reads kernel param(s): {', '.join(node['params'])}"
                       f"  (launch constant, identical in both runs)")
    return out


def _anomaly_section(trace: dict) -> Tuple[List[str], List[dict]]:
    sub = {s["id"]: s for s in trace["subexprs"]}
    # The first record per sub_id is its earliest anomaly; carry its iteration, or a NaN born
    # at iter 17 would be explained from iter-0 inputs.
    bad = [(r["tid"], r["sub_id"], r.get("iter", 0), r["value"])
           for r in trace["records"] if _is_bad(r["value"])]
    if not bad:
        return [], []
    out = [f"## Anomalies — {len(bad)} NaN/Inf value(s) captured", ""]
    seen = set()
    firsts: List[dict] = []
    for tid, sid, it, v in bad:
        if sid in seen:
            continue
        seen.add(sid)
        s = sub[sid]
        # loops fire once per iteration, so records and threads are counted separately
        n = sum(1 for (_t, sd, _i, _v) in bad if sd == sid)
        ntid = len({_t for (_t, sd, _i, _v) in bad if sd == sid})
        at = f" iter {it}" if it else ""
        out.append(f"- line {s['line']}: `{s['text']}` ({s['temp'] or s.get('op') or '?'})"
                   f" — {n} value(s) across {ntid} thread(s), first e.g. tid {tid}{at}"
                   f" = {_fmt_scalar(v, s.get('dtype', ''))}")
        firsts.append({"sub_id": sid, "tid": tid, "iter": it,
                       "line": s["line"], "text": s["text"]})
    out.append("")
    return out, firsts


def _trace_cap(trace: dict) -> Optional[int]:
    """The device iteration cap this capture ran with (its ``device_cap.k``), or None: a plain
    trace runs uncapped."""
    k = (trace.get("device_cap") or {}).get("k") if isinstance(trace, dict) else None
    return k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else None


def _classify_spin(trace: dict) -> Tuple[str, Optional[int], Optional[str]]:
    """(kind, line, text): LIVELOCK when a body computation hit the device cap or the buffer
    flooded, DEADLOCK when only a condition was re-evaluated, located at the never-false loop
    condition. Classified on the frontier loop only: an earlier finite loop stays capped long
    after it stopped and would misread `for(...){...} while(go[0]==0){}` as a livelock."""
    sub = {s["id"]: s for s in trace["subexprs"]}
    max_it: Dict[int, int] = {}
    last_seq: Dict[int, int] = {}
    for r in trace["records"]:
        sid = r["sub_id"]
        if r.get("iter", 0) > max_it.get(sid, -1):
            max_it[sid] = r.get("iter", 0)
        if r.get("seq", 0) > last_seq.get(sid, -1):
            last_seq[sid] = r.get("seq", 0)
    # Explain's own cap marks a long-running body here, whatever cap the trace ran with,
    # because a smaller cap would admit a loop that finished before the frontier. Only the
    # verdict's words read the trace's own cap (_verdict_single).
    capped = [sid for sid, mi in max_it.items() if mi >= _DEVICE_ITER_CAP - 1]

    fr = trace.get("frontier", []) or []
    frontier_sids = [f["sub_id"] for f in fr if f.get("sub_id") in sub]
    if not frontier_sids and capped:
        frontier_sids = [max(capped, key=lambda s: last_seq.get(s, -1))]
    body_spun = any(not sub[s].get("cond") and not sub[s].get("probe")
                    for s in frontier_sids)
    kind = "livelock" if (body_spun or trace.get("cap_reached")) else "deadlock"
    # A watchdog "deadlock" (the probe buffer did not move) wins over the heuristic; its
    # "livelock" does not, since a spin on a bare condition still bumps the suppressed counter.
    measured = (trace.get("hang") or {}).get("verdict") \
        if isinstance(trace.get("hang"), dict) else None
    if measured == "deadlock":
        kind = "deadlock"

    # The capped `cond` still firing at the end, not the first by id (maybe a finished loop).
    capped_conds = [s for s in capped if sub[s].get("cond")]
    if capped_conds:
        s = max(capped_conds, key=lambda s: last_seq.get(s, -1))
        return kind, sub[s]["line"], sub[s]["text"]
    if frontier_sids:
        s = frontier_sids[0]
        return kind, sub[s]["line"], sub[s]["text"]
    return kind, None, None


def _stuck_section(trace: dict) -> Tuple[List[str], List[dict]]:
    sub = {s["id"]: s for s in trace["subexprs"]}
    kind, _cl, _ct = _classify_spin(trace)
    if kind == "livelock":
        title = ("Livelock — kernel is actively spinning (never exits); where each warp "
                 "last was in the loop")
    else:
        title = "Deadlock — kernel did not complete; where each warp is stuck"
    out = [f"## {title}", ""]
    bywarp: dict = {}
    for fr in trace.get("frontier", []):
        bywarp.setdefault(fr["warp"], {}).setdefault(fr["sub_id"], []).append(fr["tid"])
    frontier: List[dict] = []
    for warp in sorted(bywarp):
        for sid, tids_at in sorted(bywarp[warp].items()):
            s = sub[sid]
            rng = f"{min(tids_at)}-{max(tids_at)}" if len(tids_at) > 1 else str(tids_at[0])
            out.append(f"- warp {warp}: threads {rng} last reached line {s['line']} "
                       f"`{s['text']}` ({s['temp'] or s.get('op') or '?'})")
            frontier.append({"warp": warp, "sub_id": sid, "line": s["line"],
                             "text": s["text"], "threads": sorted(tids_at)})
    out.append("")
    return out, frontier


def _thread_waveform(trace: dict, tids: List[int], max_records: int = 40) -> List[str]:
    sub = {s["id"]: s for s in trace["subexprs"]}
    by_tid: dict = {}
    for r in trace["records"]:
        by_tid.setdefault(r["tid"], []).append(r)
    out: List[str] = []
    for tid in tids:
        recs = sorted(by_tid.get(tid, []), key=lambda r: r["seq"])
        if not recs:
            continue
        out.append(f"### thread {tid}")
        n_total = len(recs)
        if n_total > max_records:
            recs = recs[:max_records]
        last_line = None
        for r in recs:
            s = sub[r["sub_id"]]
            if r.get("elided"):
                out.append(f"    … {r['elided']} iterations omitted …")
                last_line = None
            if s["line"] != last_line:
                out.append(f"  line {s['line']}:")
                last_line = s["line"]
            mark = "  <-- NaN/Inf" if _is_bad(r["value"]) else ""
            label = (s["temp"] or s.get("op") or "?") + (f"#{r['iter']}" if r.get("iter") else "")
            note = f"  x{r['count']} (constant)" if r.get("count", 1) > 1 else ""
            val = _fmt_scalar(r["value"], s.get("dtype", ""))
            out.append(f"    {label:8} = {val:18} {s['text']}{mark}{note}")
        if n_total > max_records:
            out.append(f"    … +{n_total - max_records} more records (not shown; "
                       f"loop/spin — see the frontier above) …")
        out.append("")
    return out


def _alignment_caveat(method: Optional[str]) -> str:
    """The caveat for how the diff paired sub-expressions (``tdiff.subexpr_map.method``)."""
    if method == "identical":
        return ("- Both traces carry one sub-expression table, so sub-expressions pair by id "
                "and none is CHANGED; a record only one run made (a path one side took) has "
                "nothing to be compared with.")
    if isinstance(method, str) and method.startswith("function position"):
        return ("- Two kernels of one file are paired by **function position**: a "
                "sub-expression both kernels reach pairs with itself, and what only one kernel "
                "reaches pairs in source order on what it computes (text, operator, probe role, "
                "condition). One left without a counterpart is reported as CHANGED and is NOT "
                "value-compared by the diff — that is where the two kernels differ.")
    return ("- Sub-expression alignment across an edited kernel is by (temp, text, line, "
            "column). Sub-expressions whose **text changed** are reported as CHANGED and are "
            "NOT value-compared by the diff — they are listed as the prime suspects (a changed "
            "input is where an edit enters the dataflow).")


def _caveats(trace_a: dict, trace_b: Optional[dict], aligned: bool,
             extra: List[str], diff: bool = True, method: Optional[str] = None) -> List[str]:
    out = ["## Caveats (read before trusting a conclusion)", ""]
    if diff:
        out.append("- Values are compared **bitwise** (NaN==NaN, but -0.0 != 0.0 and "
                   "float rounding noise counts as a divergence). A tiny last-bit "
                   "difference is float noise; a large or structured one is a real bug.")
    if not aligned:
        out.append("- The split-parts reads graph could NOT be id-aligned with the "
                   "trace sub-expressions, so the **dependency chain was omitted**. "
                   "The first-divergence line and values above are still exact.")
    for t, who in ((trace_a, "A" if diff else ""), (trace_b, "B")):
        if t is None:
            continue
        label = f"Trace {who}" if who else "The trace"
        if t.get("overflow") or t.get("cap_reached"):
            out.append(f"- {label} hit the capture cap (LIS_TRACE_CAPACITY) — it is a "
                       "bounded PREFIX of an unbounded (livelock?) run; later records are missing.")
        if t.get("collapsed"):
            out.append(f"- {label} had pathological loops collapsed (run/head/tail with "
                       "elided middles); omitted loop iterations were NOT traced or diffed.")
        if t.get("deadlock"):
            out.append(f"- {label} did not complete (timeout); it is a partial trace up to the "
                       "stuck point, not a completed run.")
        # Only a capture built with a device cap has one (a plain trace runs uncapped, and its
        # loops are bounded by the host collapse above), and the cap is that capture's own k.
        cap = _trace_cap(t)
        if cap:
            out.append(f"- {label} recorded at most the first {cap} loop iterations of each "
                       "sub-expression per warp (a device-side cap so loops/livelocks stay "
                       "bounded); later iterations of a longer loop are NOT captured.")
        calls = calls_not_recorded_lines(t)
        if calls:
            out += [f"- {label} does not record every call:", *calls]
    if diff:
        out.append(_alignment_caveat(method))
    out.append("- `def` parts and plain `=` stores of their own split temp (e.g. `float near = "
               "t15;`) alias a temp and are not separately captured — the chain walks "
               "THROUGH them to the temp that holds the value; a store of anything else "
               "(`out[i] = acc`, `s += t28`) records the stored value directly on the store part, "
               "except a float `+=` or `-=` of a possible product, which records only the term.")
    out.extend(f"- {e}" for e in extra)
    out.append("")
    return out


# SASS layers built from the artifacts and traces the web UI uses; an absent layer prints a
# one-line reason, never a fabricated number.

_base_op = sasstext.base_opcode


def _ctrl_str(c) -> str:
    """``[stall, y, wb, rb, wait, reuse]`` as ``S05 Y wb2 rb1 w{013}`` (the UI control gutter),
    ``(no encoding)`` for None."""
    if not c:
        return "(no encoding)"
    stall, y, wb, rb, wait = c[0], c[1], c[2], c[3], c[4]
    out = ["S%02d" % int(stall)]
    if y:
        out.append("Y")
    if wb != 7:
        out.append("wb%d" % wb)
    if rb != 7:
        out.append("rb%d" % rb)
    bits = "".join(str(k) for k in range(6) if (int(wait) >> k) & 1)
    if bits:
        out.append("w{%s}" % bits)
    return " ".join(out)


def _operand_delta(a_sass: str, b_sass: str) -> str:
    """Token delta between two SASS strings; '' when they tokenize identically."""
    at, bt = _SASS_TOK.findall(a_sass), _SASS_TOK.findall(b_sass)
    a_only: List[str] = []
    b_only: List[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, at, bt).get_opcodes():
        if tag in ("replace", "delete"):
            a_only += at[i1:i2]
        if tag in ("replace", "insert"):
            b_only += bt[j1:j2]
    if not a_only and not b_only:
        return ""
    return "A[%s] -> B[%s]" % (" ".join(a_only), " ".join(b_only))


def _pick_fn(functions: dict, kernel: str) -> Optional[str]:
    """The function key for ``kernel``: exact, else the sole substring match, else the sole function."""
    if not functions:
        return None
    if kernel in functions:
        return kernel
    subs = [f for f in functions if kernel and (kernel in f or f in kernel)]
    if len(subs) == 1:
        return subs[0]
    if len(functions) == 1:
        return next(iter(functions))
    return None


def _rows_by_idx(art: dict, fn: str) -> Dict[int, dict]:
    return {r["idx"]: r for r in (art["functions"][fn].get("split_insns") or [])
            if "label" not in r}


def _orig_line(art: Optional[dict], r: dict) -> str:
    """A split-SASS row's location in original source lines; a row with no part says
    `split line N` so it cannot read as an original line."""
    parts = (art or {}).get("parts") or []
    part = r.get("part")
    if part is not None and 0 <= part < len(parts):
        sl = parts[part].get("start_line")
        if sl is not None:
            return "line %s" % sl
    ln = r.get("line")
    return "split line %s" % ln if ln is not None else "line ?"


def _rows_by_part(rows_by_idx: Dict[int, dict]) -> Dict[Optional[int], List[dict]]:
    d: Dict[Optional[int], List[dict]] = {}
    for r in rows_by_idx.values():
        d.setdefault(r.get("part"), []).append(r)
    for v in d.values():
        v.sort(key=lambda r: r["idx"])
    return d


def _block_of(flow: dict) -> Dict[int, int]:
    m: Dict[int, int] = {}
    for b in flow.get("blocks") or []:
        for i in range(b["first"], b["last"] + 1):
            m[i] = b["id"]
    return m


def _seq_str(seq: List[int]) -> str:
    """``[0,1,2,2,2,3]`` -> ``0,1,2x3,3``."""
    out: List[str] = []
    i = 0
    while i < len(seq):
        j = i
        while j + 1 < len(seq) and seq[j + 1] == seq[i]:
            j += 1
        n = j - i + 1
        out.append("B%d%s" % (seq[i], ("x%d" % n) if n > 1 else ""))
        i = j + 1
    return " ".join(out)


def _pct(x: int, total: int) -> str:
    return "%d%%" % round(100.0 * x / total) if total else "-"


def _mode_of(trace: Optional[dict]) -> dict:
    """build_artifact's keywords for a SASS layer in ``trace``'s build mode: a trace of a verbatim
    build (verify "off") grounds on a verbatim build, whose statements its values join, and never
    on a line-split one (match.mode_switch)."""
    return {"verbatim": True, "verify_identity": False} if (trace or {}).get("verbatim") else {}


def _build_match(a_path: str, a_kernel: str, b_path: str, b_kernel: str,
                 arch: str, ta: dict, tb: dict):
    """Build and align the A (reference) and B SASS artifacts, each in its trace's build mode
    -> (match, art_a, art_b, reason); the value layer reuses the bundle's traces, so only two
    compiles are added."""
    import shutil
    import tempfile
    try:
        from .match import match_artifacts
        from .pipeline import build_artifact
    except Exception as e:                                     # pragma: no cover
        return None, None, None, "SASS match layer unavailable (%s)" % e
    work = tempfile.mkdtemp(prefix="lis_explain_match_")
    try:
        art_a = build_artifact(a_path, arch=arch, workdir=os.path.join(work, "a"), **_mode_of(ta))
        art_b = build_artifact(b_path, arch=arch, workdir=os.path.join(work, "b"), **_mode_of(tb))
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return None, None, None, "SASS artifact build failed (%s)" % e
    if not (art_a.get("compiled") and art_b.get("compiled")):
        shutil.rmtree(work, ignore_errors=True)
        return None, art_a, art_b, ("one or both kernels did not compile for the "
                                    "SASS layer — match omitted")
    try:
        m = match_artifacts(art_a, art_b, trace_a=ta, trace_b=tb)
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return None, art_a, art_b, "SASS match failed (%s)" % e
    shutil.rmtree(work, ignore_errors=True)                   # dicts are self-contained
    return m, art_a, art_b, None


def _match_section(m: dict, art_a: dict, art_b: dict, cap: int = 40) -> List[str]:
    """The MATCH section: per-function alignment, non-exact pairs with their operand delta,
    unmatched instructions and value verdicts; long lists end with ``+N more``."""
    out = ["## SASS match (A reference vs B under test)", ""]
    out.append("Instruction-level alignment of the two compiled kernels' SASS, so a "
               "source divergence can be pinned to the exact instruction pair. Tiers "
               "name the evidence (`exact` = bitwise-identical up to register/schedule "
               "renaming; weaker tiers = operands or opcode drifted). Value verdicts are "
               "bitwise trace ground truth on the matched pairs.")
    out.append("")
    funcs = m.get("functions") or []
    if not funcs:
        note = "; ".join(m.get("notes") or []) or "no function pair aligned"
        out.append("_No function pair could be aligned (%s)._" % note)
        out.append("")
        return out

    vcount: Counter = Counter()
    dmis: List[dict] = []
    for pr in (m.get("part_map") or {}).get("pairs", []):
        v = pr.get("value")
        if v:
            vcount[v] += 1
        if v == "domain-mismatch":
            dmis.append(pr)

    for f in funcs:
        st = f["stats"]
        tiers = st.get("tiers") or {}
        # percent of matched pairs; matched_b counts distinct B rows and could pass 100%
        n_pairs = sum(tiers.values())
        n_exact = tiers.get("exact", 0) + tiers.get("exact-occurrence", 0)
        pct_exact = _pct(n_exact, n_pairs) if n_pairs else "-"
        tstr = ", ".join("%s %d" % (k, v) for k, v in
                         sorted(tiers.items(), key=lambda kv: -kv[1]))
        out.append("- function `%s` <-> `%s`: A %d/%d (%s%%) matched, B %d/%d (%s%%) — "
                   "unmatched A %d, B %d"
                   % (f["a"], f["b"], st["matched_a"], st["a_insns"], st["pct_a"],
                      st["matched_b"], st["b_insns"], st["pct_b"],
                      st["unmatched_a"], st["unmatched_b"]))
        out.append("    - tiers: %s   (%s of the %d matched pairs are tier `exact`)"
                   % (tstr or "-", pct_exact, n_pairs))
    out.append("")

    # Zero pairs with a verdict is NOT CHECKED: equality over an empty set confirms nothing.
    total_v = sum(vcount.values())
    inputs = m.get("inputs") or {}
    if inputs.get("same") is False:
        out.append("- value verdicts: none — the two traces ran on different "
                   "inputs (%s), so no matched pair is compared. This is "
                   "'not checked', not evidence either way." % inputs.get("note"))
    elif total_v == 0:
        out.append("- value verdicts: none available — the value layer did not reach "
                   "these pairs (no trace-comparable matched sub-expression). This is "
                   "'not checked', not evidence of 'no divergence'.")
    else:
        out.append("- value verdicts (bitwise trace) over the %d matched source "
                   "sub-expression(s) that carry one: confirmed %d, diverged %d, "
                   "domain-mismatch %d"
                   % (total_v, vcount.get("confirmed", 0), vcount.get("diverged", 0),
                      vcount.get("domain-mismatch", 0))
                   + (", partial %d (a capture is partial: those pairs agree "
                      "over the kept records only, which is not confirmation)"
                      % vcount["partial"] if vcount.get("partial") else ""))
        if not dmis:
            out.append("    - domain-mismatch: none (no matched pair with a value verdict "
                       "had a lane go silent on one side)")
        else:
            out.append("    - DOMAIN-MISMATCH (values agree where both ran, but the record "
                       "domains differ — a lane went silent on one side; often THE signal):")
            for pr in dmis[:cap]:
                dom = pr.get("value_domain") or {}
                ta_txt = (art_a["parts"][pr["a"]].get("text")
                          if pr["a"] < len(art_a.get("parts") or []) else None)
                tb_txt = (art_b["parts"][pr["b"]].get("text")
                          if pr["b"] < len(art_b.get("parts") or []) else None)
                out.append("        - `%s` <-> `%s`: A-only %d cell(s), B-only %d cell(s)"
                           % (ta_txt, tb_txt, dom.get("a_only", 0), dom.get("b_only", 0)))
            if len(dmis) > cap:
                out.append("        - +%d more (see the match artifact)" % (len(dmis) - cap))
    out.append("")

    for f in funcs:
        ra = _rows_by_idx(art_a, f["a"])
        rb = _rows_by_idx(art_b, f["b"])
        nonexact = [p for p in f.get("insn_pairs", [])
                    if p["tier"] not in ("exact", "exact-occurrence")]
        out.append("### `%s` <-> `%s` — drifted pairs & unmatched" % (f["a"], f["b"]))
        if not nonexact:
            out.append("- non-exact matched pairs: none (every matched pair is tier `exact`)")
        else:
            out.append("- non-exact matched pairs (operands/opcode drifted):")
            for p in nonexact[:cap]:
                a = ra.get(p["a"], {})
                b = rb.get(p["b"], {})
                delta = _operand_delta(a.get("sass", ""), b.get("sass", ""))
                vtag = "  value %s" % p["value"] if p.get("value") else ""
                dtag = "  %s" % delta if delta else ""
                out.append("    - tier `%s`  A@%#06x `%s` <-> B@%#06x `%s`%s%s"
                           % (p["tier"], int(a.get("addr") or 0), a.get("sass", "?"),
                              int(b.get("addr") or 0), b.get("sass", "?"), dtag, vtag))
            if len(nonexact) > cap:
                out.append("    - +%d more non-exact pairs (see the match artifact)"
                           % (len(nonexact) - cap))
        una = f.get("unmatched", {}).get("a", [])
        unb = f.get("unmatched", {}).get("b", [])
        if not (una or unb):
            out.append("- unmatched instructions: none")
        else:
            out.append("- unmatched instructions (no counterpart on the other side):")
            for i in una[:cap]:
                r = ra.get(i, {})
                out.append("    - A only: A@%#06x `%s` (%s, part %s)"
                           % (int(r.get("addr") or 0), r.get("sass", "?"),
                              _orig_line(art_a, r), r.get("part")))
            if len(una) > cap:
                out.append("    - +%d more A-only (see the match artifact)" % (len(una) - cap))
            for i in unb[:cap]:
                r = rb.get(i, {})
                out.append("    - B only: B@%#06x `%s` (%s, part %s)"
                           % (int(r.get("addr") or 0), r.get("sass", "?"),
                              _orig_line(art_b, r), r.get("part")))
            if len(unb) > cap:
                out.append("    - +%d more B-only (see the match artifact)" % (len(unb) - cap))
        out.append("")
    return out


def _match_anchor(fd: Optional[dict], m: dict, art_a: dict, art_b: dict,
                  a_sid_to_part: Optional[Dict[int, int]]) -> Optional[str]:
    """The first divergence pinned to its matched SASS pair, or None. ``fd.sub_id`` is in A
    trace space and must go through ``a_sid_to_part`` (probes shift later ids), or the anchor
    pins the wrong row."""
    if not fd or not (m.get("functions")) or a_sid_to_part is None:
        return None
    a_part = a_sid_to_part.get(fd["sub_id"])
    if a_part is None:
        return None
    a2b = {p["a"]: p["b"] for p in (m.get("part_map") or {}).get("pairs", [])}
    b_part = a2b.get(a_part)
    if b_part is None:
        return None
    label = fd.get("temp") or fd.get("op") or "?"
    found_rows = False
    for f in m["functions"]:
        ra = _rows_by_idx(art_a, f["a"])
        rb = _rows_by_idx(art_b, f["b"])
        b_rows = {i for i, r in rb.items() if r.get("part") == b_part}
        if b_rows:
            found_rows = True
        pairs = [p for p in f.get("insn_pairs", []) if p["b"] in b_rows]
        if not pairs:
            continue
        p = pairs[0]
        a, b = ra.get(p["a"], {}), rb.get(p["b"], {})
        vtag = ", value %s" % p["value"] if p.get("value") else ""
        extra = "  (+%d more matched row(s))" % (len(pairs) - 1) if len(pairs) > 1 else ""
        return ("- SASS anchor: the diverging `%s` (%s) is B@%#06x `%s`, matched to "
                "A@%#06x `%s` (tier %s%s).%s"
                % (fd["text"], label, int(b.get("addr") or 0), b.get("sass", "?"),
                   int(a.get("addr") or 0), a.get("sass", "?"), p["tier"], vtag, extra))
    if found_rows:
        return ("- SASS anchor: the diverging `%s` (%s) maps to B SASS with no matched A "
                "counterpart (added/changed in B — see the SASS match section)." % (fd["text"], label))
    return ("- SASS anchor: the diverging `%s` (%s) has no distinct SASS row of its own "
            "(folded/aliased into neighbouring instructions)." % (fd["text"], label))


def _single_layers(path: str, kernel: str, arch: str, trace: Optional[dict]):
    """Build ONE kernel's artifact with ``trace``, in its build mode, so the latency path can
    ground on it -> (flow, latency, fn, art, reason)."""
    import shutil
    import tempfile
    try:
        from .pipeline import build_artifact
        from .json_indent import dump_json
    except Exception as e:                                     # pragma: no cover
        return None, None, None, None, "SASS layers unavailable (%s)" % e
    work = tempfile.mkdtemp(prefix="lis_explain_single_")
    tdir = os.path.join(work, "traces")
    os.makedirs(tdir, exist_ok=True)
    # build_artifact re-validates the trace and rejects a deadlocked or overflowed one.
    if trace is not None and "error" not in trace:
        with open(os.path.join(tdir, "%s.trace.json" % kernel), "w") as fh:
            dump_json(trace, fh)
    try:
        art = build_artifact(path, arch=arch, workdir=os.path.join(work, "art"),
                             trace_dir=tdir, **_mode_of(trace))
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return None, None, None, None, "SASS artifact build failed (%s)" % e
    shutil.rmtree(work, ignore_errors=True)                   # art is self-contained
    if not art.get("compiled"):
        return None, None, None, art, "kernel did not compile for the SASS layers"
    fn = _pick_fn(art.get("functions") or {}, kernel)
    if fn is None:
        return None, None, None, art, ("could not identify `%s` among compiled "
                                       "functions %s" % (kernel, list((art.get("functions") or {}))))
    F = art["functions"][fn]
    flow, latency = F.get("flow"), F.get("latency")
    reason = None
    if flow is None:
        reason = _note_for(art, "sassflow[%s]" % fn) or ("no flow for this function "
                 "(fail-closed in the SASS dataflow layer — see the artifact notes)")
    return flow, latency, fn, art, reason


def _note_for(art: Optional[dict], needle: str) -> Optional[str]:
    for n in (art or {}).get("notes") or []:
        if needle in n:
            return n
    return None


def _flow_section(flow: Optional[dict], latency: Optional[dict], fn: str,
                  chain: List[dict], art: Optional[dict], reason: Optional[str],
                  parts_aligned: bool = True,
                  sub_to_part: Optional[Dict[int, int]] = None) -> List[str]:
    """The FLOW section: block structure (loop headers with traced trip counts, flags), then
    each chain sub-expression with SASS rows, control bits, block and register producers."""
    out = ["## SASS control flow & dataflow (function `%s`)" % fn, ""]
    if flow is None:
        out.append("_Flow layer absent: %s._" % (reason or "no flow for this function "
                                                 "(fail-closed — see the artifact notes)"))
        out.append("")
        return out
    out.append("Exact CFG + toolchain-emitted control bits + register def-use over the "
               "verified-identical split SASS (nvdisasm `-g` encodings + the `-plr` "
               "liveness oracle). Def-use is exact over the CFG; anything less is flagged.")
    out.append("")

    path = (latency or {}).get("path") if latency else None
    counts = {c["block"]: c["count"] for c in (path.get("counts") or [])} \
        if (path and path.get("resolved")) else {}
    blocks = flow.get("blocks") or []
    # A block detached from entry is reached only via CALL (e.g. the FP-division slowpath).
    unreach = set((flow.get("validation") or {}).get("unreachable_blocks") or [])
    kernel_loops, slow_loops = [], []
    for b in blocks:
        if b.get("loop_header"):
            lab = b.get("label") or "?"
            trip = counts.get(b["id"])
            tstr = "[x%d traced]" % trip if trip is not None else "[trips untraced]"
            (slow_loops if b["id"] in unreach else kernel_loops).append(
                "B%d `%s` %s" % (b["id"], lab, tstr))
    line = "- %d basic block(s)" % len(blocks)
    if unreach:
        line += ("; %d block(s) are detached from kernel entry (reached only via CALL — "
                 "a compiler runtime subroutine such as the FP-division slowpath, NOT "
                 "kernel control flow)" % len(unreach))
    out.append(line)
    out.append("- kernel loop headers: " + (", ".join(kernel_loops) if kernel_loops
                                            else "none (reachable from entry)"))
    if slow_loops:
        out.append("- runtime-subroutine loop headers (division/other slowpath — NOT "
                   "kernel loops): " + ", ".join(slow_loops))

    val = flow.get("validation") or {}
    dmode = val.get("dataflow_mode", "?")
    live_ok = "ok" if val.get("computed_liveness_superset_ok") else "NOT ok (see flags)"
    out.append("- def-use dataflow: %s; liveness superset check: %s; %d use(s) without a "
               "reaching def" % (dmode, live_ok, val.get("uses_without_def_total", 0)))
    flags = flow.get("flags") or {}
    if flags:
        parts_f = []
        for k, v in flags.items():
            if isinstance(v, list) and len(v) > 20:      # verbatim, but bounded
                parts_f.append("%s=[%s, +%d more]"
                               % (k, ", ".join(map(str, v[:20])), len(v) - 20))
            else:
                parts_f.append("%s=%s" % (k, v))
        out.append("- flow flags (verbatim): " + "; ".join(parts_f))
    out.append("")

    # Chain `sub` is a clean-split index and SASS rows are keyed by artifact part: link them
    # only when the two align, else say why.
    if chain and not parts_aligned:
        out.append("_Chain-to-SASS augmentation omitted: the artifact parts are not "
                   "id-aligned with the trace sub-expressions (content-join), so a "
                   "chain node cannot be mapped to its SASS rows reliably._")
        out.append("")
        return out
    rbi = _rows_by_idx(art, fn) if art else {}
    rbp = _rows_by_part(rbi)
    if sub_to_part is not None:
        # map each node to artifact space; a node with no counterpart is dropped
        chain = [dict(nd, sub=sub_to_part[nd["sub"]]) for nd in (chain or [])
                 if nd["sub"] in sub_to_part]
    chain_rows = [nd for nd in (chain or []) if rbp.get(nd["sub"])]
    if chain_rows:
        out.append("### Dependency-chain sub-expressions in SASS")
        out.append("Each source sub-expression on the chain above, with its SASS row(s), "
                   "control bits, block, and exact register producers (flow def-use).")
        out.append("")
        out += _flow_chain_lines(chain_rows, flow, rbi, rbp)
        out.append("")
    return out


def _flow_chain_lines(chain_rows: List[dict], flow: dict, rbi: Dict[int, dict],
                      rbp: Dict[Optional[int], List[dict]],
                      cap_nodes: int = 10, cap_rows: int = 2,
                      cap_prod: int = 3) -> List[str]:
    regs = flow.get("regs") or []
    block_of = _block_of(flow)
    ctrl = flow.get("ctrl") or []
    prod_by_use: Dict[int, List[Tuple[int, int]]] = {}
    for u, d, rb in (flow.get("raw_deps") or []):
        prod_by_use.setdefault(u, []).append((d, rb))
    out: List[str] = []
    for nd in chain_rows[:cap_nodes]:
        label = nd.get("temp") or nd.get("op") or "?"
        out.append("- `%s` (%s, line %s):" % (nd["text"], label, nd["line"]))
        rows = rbp.get(nd["sub"]) or []
        for r in rows[:cap_rows]:
            idx = r["idx"]
            c = ctrl[idx] if 0 <= idx < len(ctrl) else None
            prods = prod_by_use.get(idx, [])
            pstr = ""
            if prods:
                items = []
                for d, rb in prods[:cap_prod]:
                    reg = regs[rb] if 0 <= rb < len(regs) else "r%d" % rb
                    dop = _base_op(rbi.get(d, {}).get("sass", ""))
                    items.append("%s<-idx%d(%s)" % (reg, d, dop or "?"))
                pstr = "  <- " + ", ".join(items)
                if len(prods) > cap_prod:
                    pstr += " +%d" % (len(prods) - cap_prod)
            out.append("    B%s idx%d `%s`  ctrl %s%s"
                       % (block_of.get(idx, "?"), idx, r["sass"], _ctrl_str(c), pstr))
        if len(rows) > cap_rows:
            out.append("    … +%d more SASS row(s) for this sub-expression" % (len(rows) - cap_rows))
    if len(chain_rows) > cap_nodes:
        out.append("- … +%d more chain sub-expression(s) with SASS rows (see the source "
                   "chain above)" % (len(chain_rows) - cap_nodes))
    return out


def _latency_section(latency: Optional[dict], fn: str, art: Optional[dict],
                     trace: Optional[dict], reason: Optional[str]) -> List[str]:
    """The LATENCY section: the single-warp executed-path replay with its span, per-class
    breakdown, top-5 critical constraints and honesty lines."""
    out = ["## Single-warp latency (function `%s`)" % fn, ""]
    if latency is None:
        out.append("_Latency layer absent: %s._" % (reason or "no flow layer to replay"))
        out.append("")
        return out
    out.append("Cycle model of ONE warp down its traced CFG path: the compiler's control "
               "bits ARE the schedule (exact issue spacing for fixed-latency chains); only "
               "the scoreboard-wait durations are latency-class estimates. Single warp = no "
               "occupancy, no latency hiding, cache level is a model input.")
    out.append("")
    src = latency.get("classes_source", "?")
    path = latency.get("path")
    if not path:
        why = _note_for(art, "latency-path[%s]" % fn) or \
            "no validated trace grounded a single-warp path"
        if trace is not None:
            if trace.get("deadlock"):
                why = "the trace deadlocked — no completed single-warp path"
            elif trace.get("overflow") or trace.get("cap_reached"):
                why = "the trace hit the capture cap (loop/livelock) — path not groundable"
        out.append("- per-block issue replay present (isolated block model); executed-path "
                   "NOT available: %s." % why)
        out.append("- class table: %s" % src)
        out.append("")
        return out
    if not path.get("resolved"):
        out.append("- executed-path NOT resolved — the traced evidence did not pin a unique "
                   "single-warp path; the isolated per-block model stays authoritative. Reason(s):")
        flags = (path.get("flags") or [])[:6]
        for fl in flags:
            out.append("    - %s" % fl)
        if not flags:
            out.append("    - (no structured flag recorded — the executed-path solver did "
                       "not resolve; see the artifact's latency.path)")
        out.append("- class table: %s" % src)
        out.append("")
        return out

    cp = path.get("critical_path") or {}
    span = int(cp.get("span") or 0)
    stall = int(cp.get("stall_cy") or 0)
    wbc = cp.get("wait_by_class") or {}
    rbi = _rows_by_idx(art, fn) if art else {}

    out.append("- warp %s, %s active lane(s); executed path: %s"
               % (path.get("warp"), path.get("warp_active_lanes"),
                  _seq_str(path.get("sequence") or [])))
    out.append("- issue span: %d cycles (end-to-end issue; drain end_all %s)"
               % (span, path.get("end_all")))
    out.append("- what your time is made of (critical chain, %d cy = 100%%):" % span)
    out.append("    - %6d cy  (%s)  exact stalls (compiler control bits)"
               % (stall, _pct(stall, span)))
    ctab = latency.get("classes") or {}
    for cls, cy in sorted(wbc.items(), key=lambda kv: -kv[1]):
        prov = str((ctab.get(cls) or {}).get("provenance") or "")
        what = ("UNMEASURED placeholder, not a latency"
                if prov.startswith("unmeasured:") else "class-table estimate")
        out.append("    - %6d cy  (%s)  scoreboard wait on %s (%s)"
                   % (cy, _pct(cy, span), cls, what))
    # a loop body recurs: each instruction once, with its largest gap
    best: Dict[int, dict] = {}
    occ: Counter = Counter()
    for e in path.get("critical_path", {}).get("top", []):
        occ[e["idx"]] += 1
        cur = best.get(e["idx"])
        if cur is None or e.get("delta", 0) > cur.get("delta", 0):
            best[e["idx"]] = e
    top = sorted(best.values(), key=lambda e: -e.get("delta", 0))[:5]
    if top:
        out.append("- top critical-chain constraints (largest issue gaps; a looping row "
                   "is shown once):")
        for e in top:
            sass = rbi.get(e["idx"], {}).get("sass", "idx%d" % e["idx"])
            tag = ""
            if e.get("wait_class"):
                if e.get("wait_cy", 0) > 0:
                    tag = ("  waits SB%s on %s <- setter idx%s"
                           % (e.get("sb"), e["wait_class"], e.get("setter_idx")))
                else:
                    tag = ("  issue bound by SB%s <- idx%s (%s); gap absorbed by stalls"
                           % (e.get("sb"), e.get("setter_idx"), e["wait_class"]))
            rec = ("  (recurs %dx in the critical top)" % occ[e["idx"]]
                   if occ[e["idx"]] > 1 else "")
            out.append("    - +%5d cy  B%s idx%d `%s`%s%s"
                       % (int(e.get("delta") or 0), e.get("block"), e["idx"], sass, tag, rec))
    out.append("- honesty:")
    out.append("    - scoreboard-wait cycles are latency-CLASS estimates (not measured); "
               "exact-stall cycles are the compiler's own control bits. Class table: %s."
               % src)
    iso = path.get("isolated_sum_end_issue")
    if iso is not None:
        d = span - iso
        rel = ("identical" if d == 0 else
               ("chaining saved %d cy" % (-d)) if d < 0 else ("chaining added %d cy" % d))
        out.append("    - isolated-sum baseline (each block replayed alone x its count) = "
                   "%d cy; whole-path chained = %d cy (%s)." % (iso, span, rel))
    if path.get("boundaries"):
        out.append("    - boundaries: %s" % path["boundaries"])
    for fl in (path.get("flags") or [])[:4]:
        out.append("    - reconstruction flag: %s" % fl)
    out.append("")
    return out


def _verdict_diff(td: dict) -> str:
    s = td["summary"]
    inputs = s.get("inputs") or {}
    if inputs.get("same") is False:
        # values of two different inputs say nothing about the kernels (trace.input_identity)
        return (f"INPUTS DIFFER — {inputs.get('note')}; no verdict is given "
                + ("(every compared record agrees, over different inputs)"
                   if s.get("values_identical") else
                   "(the records differ as well, which the inputs alone may "
                   "explain)"))
    if s.get("n_compared") == 0 and s.get("n_paired") and not s.get("exit_moved"):
        from .trace import nothing_compared_words
        return f"NOTHING COMPARED — {nothing_compared_words(s)}; no verdict"
    if s.get("n_compared") == 0 and not s.get("exit_moved"):
        return "NOTHING PAIRED — no record of one capture has a partner in the other; no verdict"
    if s["identical"]:
        return ("IDENTICAL" if s.get("complete", True) else
                "IDENTICAL over the captured records only (a capture is "
                "partial, so its dropped firings were not compared)")
    fd = s["first_diff"]
    if fd is not None:
        return (f"FIRST DIVERGENCE at line {fd['line']} `{fd['text']}` "
                f"(thread {fd['tid']}: A={_fmt_scalar(fd['a_value'])} B={_fmt_scalar(fd['b_value'])}); "
                f"{s['threads_diverged']}/{s['threads_compared']} threads diverge")
    if (s.get("verdict") or {}).get("reason") == "partly_paired":
        return f"NOT COMPARED — {s['verdict']['text'].split(': ', 1)[-1]}; no verdict"
    if (s.get("verdict") or {}).get("reason") in ("trips", "exits"):
        return f"DIFFERS — {s['verdict']['text'].split(': ', 1)[-1]}"
    return (f"STRUCTURAL-ONLY differences (no value divergence on matched sub-expressions; "
            f"{s['a_only']} A-only, {s['b_only']} B-only records, "
            f"{s['subexprs']['unmatched_a']} changed sub-expressions)")


def _verdict_single(trace: dict, anomalies: List[dict]) -> str:
    if trace.get("deadlock") or trace.get("cap_reached"):
        kind, cl, ct = _classify_spin(trace)
        where = f" at line {cl} `{ct}`" if cl is not None else ""
        if kind == "livelock":
            # an active spin: point at the never-false loop condition, not the last body probe
            cap = _trace_cap(trace)
            # A cap hit needs both signs. A record that reached k-1 iterations alone may be a
            # loop that ran exactly k times and finished, and the device's dropped-firing count
            # alone also counts firings of warps and sub-expressions outside its table. An
            # older record without that count is read by its iterations.
            dropped = (trace.get("device_cap") or {}).get("truncated")
            reached = bool(cap) and any(r.get("iter", 0) >= cap - 1
                                        for r in trace.get("records") or [])
            hit = reached and dropped is not False
            if cap and hit:
                why = f"device iteration cap hit, {cap}+ iterations captured"
            elif trace.get("cap_reached"):
                why = "the capture buffer filled while it ran"
            else:
                why = "a loop body was still running where the warps stopped"
            return (f"LIVELOCK — active spin ({why}); the loop condition{where} "
                    f"never became false, so the loop never exits")
        return f"DEADLOCK — no forward progress; kernel is blocked{where}"
    if anomalies:
        a = anomalies[0]
        return f"ANOMALY — NaN/Inf first at line {a['line']} `{a['text']}`"
    return "OK — kernel completed, no NaN/Inf and nothing to diff (supply --against for a comparison)"


def _changed_subexpr_section(td: dict) -> List[str]:
    """Pair the edited sub-expressions A<->B: unique (temp, text, line, col) keys pair exactly;
    shared (line, operator) groups pair positionally and are labelled so."""
    sm = td["subexpr_map"]
    ua, ub = sm["unmatched_a"], sm["unmatched_b"]
    if not (ua or ub):
        return []
    if str(sm.get("method") or "").startswith("function position"):
        out = ["## Changed sub-expressions (the two kernels differ — the prime suspects)",
               "Paired by function position, these sub-expressions have no counterpart in the "
               "other kernel, so the diff cannot align them by value. The kernels part ways "
               "HERE:", ""]
    else:
        out = ["## Changed sub-expressions (kernel edited — the prime suspects)",
               "These sub-expressions differ textually between A and B, so the diff cannot "
               "align them by value. An edit enters the dataflow HERE:", ""]
    exact_b = {e["b_id"] for e in sm["edited"] if e["b_id"] is not None}
    exact = {e["a_id"]: e for e in sm["edited"] if e["b_text"] is not None}
    rem_a = [u for u in ua if u["id"] not in exact]
    rem_b = [u for u in ub if u["id"] not in exact_b]
    grp_a: dict = {}
    grp_b: dict = {}
    for u in rem_a:
        grp_a.setdefault((u["line"], u.get("op") or ""), []).append(u)
    for u in rem_b:
        grp_b.setdefault((u["line"], u.get("op") or ""), []).append(u)
    lines_seen = set()
    for u in sorted(ua, key=lambda u: u["id"]):
        if u["id"] in exact:
            e = exact[u["id"]]
            out.append(f"- line {e['line']}: `{e['a_text']}`  (A)  ->  "
                       f"`{e['b_text']}`  (B)")
            continue
        key = (u["line"], u.get("op") or "")
        pos = grp_a[key].index(u)
        cands = grp_b.get(key, [])
        if pos < len(cands):
            out.append(f"- line {u['line']}: `{u['text']}`  (A)  ->  "
                       f"`{cands[pos]['text']}`  (B)   [positional pairing]")
            lines_seen.add(cands[pos]["id"])
        else:
            out.append(f"- line {u['line']}: `{u['text']}`  (A only — "
                       "no B counterpart)")
    for u in sorted(ub, key=lambda u: u["id"]):
        if u["id"] not in exact_b and u["id"] not in lines_seen:
            out.append(f"- line {u['line']}: `{u['text']}`  (B only — "
                       "no A counterpart)")
    out.append("")
    return out


def _per_thread_table(td: dict, cap: int = 16) -> List[str]:
    pt = [p for p in td["per_thread"] if p["first_diff"]]
    out = [f"## Per-thread first divergence ({len(pt)} of "
           f"{td['summary']['threads_compared']} compared threads diverge)", ""]
    out.append("| tid | first-diff line | sub-expression | A | B |")
    out.append("|----:|----------------:|----------------|---|---|")
    for p in pt[:cap]:
        f = p["first_diff"]
        out.append(f"| {p['tid']} | {f['line']} | `{f['text']}` | "
                   f"{_fmt_scalar(f['a_value'])} | {_fmt_scalar(f['b_value'])} |")
    if len(pt) > cap:
        out.append(f"| … | … | +{len(pt) - cap} more diverging threads | … | … |")
    out.append("")
    return out


#: what a stored-trace bundle says in place of the layers it does not build
_NO_LAYERS = ("not built: this bundle explains STORED traces and compiles nothing "
              "(the flow and latency of a stored artifact: artifact_slice; the SASS "
              "alignment of two versions: compare)")


def build_diff_bundle(a_path: str, a_kernel: str, b_path: str, b_kernel: str,
                      arch: str, grid, block, timeout: float,
                      trace_kw: Optional[dict] = None, *,
                      traces: Optional[Tuple[dict, dict]] = None,
                      includes: Optional[Tuple[List[str], List[str]]] = None,
                      layers: bool = True, sources: bool = True) -> dict:
    """The reference-comparison bundle. ``traces`` (A, B) explains existing captures;
    ``layers`` False skips the SASS match (it compiles); ``sources`` False drops listings."""
    inc_a, inc_b = includes or (_includes(a_path), _includes(b_path))
    kw = trace_kw or {}
    if traces is not None:
        ta, tb = traces
    else:
        ta = run_trace(a_path, a_kernel, arch=arch, grid=grid, block=block,
                       timeout=timeout, includes=inc_a, device_iter_cap=_DEVICE_ITER_CAP,
                       **kw)
        tb = run_trace(b_path, b_kernel, arch=arch, grid=grid, block=block,
                       timeout=timeout, includes=inc_b, device_iter_cap=_DEVICE_ITER_CAP,
                       **kw)
    for t, who in ((ta, a_kernel), (tb, b_kernel)):
        if t is None:
            return {"error": f"could not build driver for {who}"}
        if "error" in t:
            # a refusal's reason names the fix (a set of warps outside the launch, say)
            return {"error": f"{who}: {t.get('reason') or t['error']}", "stderr": t.get("stderr", "")}
    td = diff_traces(ta, tb)
    s = td["summary"]
    sm = td["subexpr_map"]

    # the bug lives in the kernel under test (B): walk B's dataflow
    b_parts, b_split, b_part_to_sid, b_sid_to_part = _aligned_split(b_path, arch, inc_b,
                                                                    tb["subexprs"])
    aligned = b_part_to_sid is not None
    a_iters = _rec_iters(ta)
    b_iters = _rec_iters(tb, b_sid_to_part)
    a2b = {aid: bid for aid, bid in sm["matched"]}
    b2a = {bid: aid for aid, bid in sm["matched"]}            # B sub_id -> A twin (exact)
    b2a_edited = {e["b_id"]: e["a_id"] for e in sm["edited"]  # (line,op) edited pairing
                  if e["b_id"] is not None}
    unmatched_b = {u["id"] for u in sm["unmatched_b"]}        # added/changed in B
    pnames = _param_names(b_path, b_kernel, inc_b)

    chain: List[dict] = []
    fd = s["first_diff"]
    # The first divergence is on a matched sub-expression, so a2b gives B's root.
    b_root_sid = a2b.get(fd["sub_id"]) if fd is not None else None
    b_root = b_sid_to_part.get(b_root_sid) if (aligned and b_root_sid is not None) else None
    if aligned and fd is not None and b_root is not None:
        chain = _dep_chain_diff(b_parts, b_part_to_sid, b_root, fd["tid"], fd.get("iter", 0),
                                a_iters, b_iters, b2a, b2a_edited, unmatched_b, pnames,
                                encodings=(value_encoding(ta), value_encoding(tb)),
                                why_unrecorded=_why_unrecorded(tb, b_sid_to_part),
                                why_in_a={x["id"]: x["not_recorded"] for x in calls_not_recorded(ta)})

    if layers:
        match, art_a, art_b, match_reason = _build_match(
            a_path, a_kernel, b_path, b_kernel, arch, ta, tb)
    else:
        match, art_a, art_b, match_reason = None, None, None, _NO_LAYERS
    # The anchor needs fd.sub_id as an A artifact part; None omits it rather than mispin.
    a_sid_to_part = _sid_to_art_part(art_a, ta) if match else None
    anchor = _match_anchor(fd, match, art_a, art_b, a_sid_to_part) if match else None

    md: List[str] = []
    md.append(f"# explain: {a_kernel}  vs  {b_kernel}   (reference-comparison mode)")
    md.append("")
    md.append("Self-contained debug bundle. Everything needed to diagnose is below; "
              "no other files or tools are required.")
    md.append("")
    md.append(f"- arch: {arch}   grid: {list(grid)}   block: {list(block)}")
    md.append(f"- A (reference) = `{a_kernel}` from `{os.path.basename(a_path)}`  "
              f"[{'deadlock' if ta.get('deadlock') else 'ran ok'}, "
              f"{ta['captured']} records]")
    md.append(f"- B (under test) = `{b_kernel}` from `{os.path.basename(b_path)}`  "
              f"[{'deadlock' if tb.get('deadlock') else 'ran ok'}, "
              f"{tb['captured']} records]")
    md.append(f"- aligned by: {sm['method']}   "
              f"(matched {s['subexprs']['matched']}, changed A {s['subexprs']['unmatched_a']} / "
              f"B {s['subexprs']['unmatched_b']})")
    md.append("")
    md.append(f"## VERDICT: {_verdict_diff(td)}")
    md.append("")

    md += _changed_subexpr_section(td)

    if fd is not None:
        md.append("## First divergence, explained")
        md.append("")
        md.append(f"The first sub-expression whose VALUE differs (earliest by execution "
                  f"order, thread {fd['tid']}):")
        md.append("")
        md.append(f"> **line {fd['line']}  `{fd['text']}`**  ({fd['temp'] or fd.get('op') or '?'})   "
                  f"A = {_fmt_scalar(fd['a_value'])}   B = {_fmt_scalar(fd['b_value'])}")
        md.append("")
        if anchor is not None:
            md.append(anchor)
            md.append("")
        if chain:
            md.append("### Dependency chain feeding it — walked over the kernel "
                      "UNDER TEST (B)'s dataflow")
            md.append("Read top-down: the diverging expression, then each input B "
                      "computed it from, with the reference (A) value beside each. "
                      "Where an input already DIFFERS, or has NO reference counterpart "
                      "(added/changed in B — a prime suspect), the fault entered there; "
                      "where inputs match but the result differs, the operation itself "
                      "is where it breaks.")
            md.append("")
            md += _chain_lines(chain, diff=True, it=fd.get("iter", 0))
            md.append("")
        elif not aligned:
            md.append("_(dependency chain omitted — split/trace alignment failed; see caveats)_")
            md.append("")
    elif not s.get("values_identical", s["identical"]) and (s.get("verdict") or {}).get("outcome") != "not_compared" \
            and (s.get("verdict") or {}).get("reason") not in ("trips", "exits"):
        md.append("## First divergence")
        md.append("")
        md.append("No matched sub-expression diverges in value; the differences are purely "
                  "structural (changed sub-expressions above and/or records present in only "
                  "one run). See the changed-sub-expressions section — that is where to look.")
        md.append("")

    if not s["identical"] and any(p["first_diff"] for p in td["per_thread"]):
        md += _per_thread_table(td)

    if match is not None:
        md += _match_section(match, art_a, art_b)
    else:
        md.append("## SASS match (A reference vs B under test)")
        md.append("")
        md.append("_SASS match unavailable: %s._" % (match_reason or "unknown"))
        md.append("")

    if sources:
        md.append("## Original source")
        md.append("")
        md.append(f"### A — {a_kernel}")
        md.append("```cpp")
        md.append(_line_numbered(ta["source"]))
        md.append("```")
        md.append("")
        md.append(f"### B — {b_kernel}")
        md.append("```cpp")
        md.append(_line_numbered(tb["source"]))
        md.append("```")
        md.append("")
        md.append("## Split source (B, under test) — one sub-expression per line, "
                  "self-describing")
        md.append("Each temp is one operation; the `//` comment is the original "
                  "sub-expression it stands for. The dependency chain above walks THIS "
                  "split: a chain node's sub_id == the Nth split part here (B, under "
                  "test), in order.")
        md.append("")
        md.append("```cpp")
        md.append(b_split.rstrip())
        md.append("```")
        md.append("")

    md += _caveats(ta, tb, aligned, [], diff=True, method=sm.get("method"))

    data = {
        "schema": "lineinfo-split/explain@1",
        "mode": "diff",
        "arch": arch, "grid": list(grid), "block": list(block),
        "a_kernel": a_kernel, "b_kernel": b_kernel,
        "verdict": _verdict_diff(td),
        "identical": s["identical"],
        "first_divergence": fd,
        "dependency_chain": chain,
        "changed_subexprs": sm["edited"],
        "per_thread": td["per_thread"],
        "aligned": aligned,
        "summary": s,
    }
    if match is not None:
        vc: Counter = Counter(pr["value"] for pr in (match.get("part_map") or {}).get("pairs", [])
                              if pr.get("value"))
        data["match"] = {
            "available": True,
            "sass_anchor": anchor,
            "functions": [{"a": f["a"], "b": f["b"], "stats": f["stats"]}
                          for f in (match.get("functions") or [])],
            "value_verdicts": dict(vc),
            "inputs": match.get("inputs"),
            "notes": match.get("notes"),
        }
    else:
        data["match"] = {"available": False, "reason": match_reason}
    return {"markdown": "\n".join(md), "data": data}


def build_single_bundle(path: str, kernel: str, arch: str, grid, block,
                        timeout: float, trace_kw: Optional[dict] = None, *,
                        trace: Optional[dict] = None,
                        includes: Optional[List[str]] = None,
                        layers: bool = True, sources: bool = True) -> dict:
    """The single-trace bundle. ``trace`` explains an existing capture; ``layers`` False
    skips flow and latency (they compile); ``sources`` False drops listings."""
    inc = includes or _includes(path)
    if trace is not None:
        t = trace
    else:
        t = run_trace(path, kernel, arch=arch, grid=grid, block=block,
                      timeout=timeout, includes=inc, device_iter_cap=_DEVICE_ITER_CAP,
                      **(trace_kw or {}))
    if t is None:
        return {"error": f"could not build driver for {kernel}"}
    if "error" in t:
        return {"error": f"{kernel}: {t.get('reason') or t['error']}", "stderr": t.get("stderr", "")}

    parts, split_src, part_to_sid, sid_to_part = _aligned_split(path, arch, inc, t["subexprs"])
    aligned = part_to_sid is not None
    a_iters = _rec_iters(t, sid_to_part)
    pnames = _param_names(path, kernel, inc)

    anom_md, anomalies = _anomaly_section(t)
    dead_md, frontier = ([], [])
    if t.get("deadlock") or t.get("cap_reached"):
        dead_md, frontier = _stuck_section(t)

    md: List[str] = []
    md.append(f"# explain: {kernel}   (single-trace mode)")
    md.append("")
    md.append("Self-contained debug bundle: a value trace of every sub-expression, with "
              "anomaly and deadlock analysis. No reference kernel was supplied, so this "
              "focuses on NaN/Inf and hangs; pass `--against <ref.cu>` for a value diff.")
    md.append("")
    md.append(f"- arch: {arch}   grid: {list(grid)}   block: {list(block)}")
    md.append(f"- run status: {'DEADLOCK' if t.get('deadlock') else ('cap-hit' if t.get('cap_reached') else 'ran ok')}"
              f"   ·   {t['captured']} records over "
              f"{len({r['tid'] for r in t['records']})} threads"
              + ("   (OVERFLOW)" if t.get("overflow") else "")
              + ("   (loops collapsed)" if t.get("collapsed") else ""))
    md.append("")
    md.append(f"## VERDICT: {_verdict_single(t, anomalies)}")
    md.append("")

    chain: List[dict] = []
    if dead_md:
        md += dead_md
    if anom_md:
        md += anom_md
        # the chain feeding the first anomaly, at the iteration where it first appeared
        first = anomalies[0]
        it = int(first.get("iter", 0))
        tid = first["tid"]
        root_part = sid_to_part.get(first["sub_id"]) if aligned else None
        if root_part is not None:
            chain = _dep_chain(parts, root_part, tid, it, a_iters, pnames,
                               why_unrecorded=_why_unrecorded(t, sid_to_part))
            if chain:
                at = f", iteration {it}" if it else ""
                md.append(f"### Inputs feeding the first anomaly (thread {tid}{at})")
                md.append("The dependency chain into the first NaN/Inf, with each input's "
                          "traced value — scan for where a finite input first produced a "
                          "non-finite result. An input last captured at an earlier loop "
                          "iteration is shown with that iteration labelled.")
                md.append("")
                md += _chain_lines(chain, diff=False, it=it)
                md.append("")

    if layers:
        flow, latency, fn_key, art, layer_reason = _single_layers(path, kernel, arch, t)
    else:
        flow, latency, fn_key, art, layer_reason = None, None, None, None, _NO_LAYERS
    # compose clean part -> sub_id -> artifact part, or the builtin-read split difference
    # drops the augmentation whole
    sid_to_art = _sid_to_art_part(art, t)
    chain_to_art = (None if sid_to_art is None else
                    {cp: sid_to_art[sid] for cp, sid in (part_to_sid or {}).items()
                     if sid in sid_to_art})
    md += _flow_section(flow, latency, fn_key or kernel, chain, art, layer_reason,
                        parts_aligned=chain_to_art is not None,
                        sub_to_part=chain_to_art)
    md += _latency_section(latency, fn_key or kernel, art, t, layer_reason)

    md.append("## Per-thread value waveform (sample)")
    md.append("")
    md.append("```")
    all_tids = sorted({r["tid"] for r in t["records"]})
    md += _thread_waveform(t, all_tids[:3])
    md.append("```")
    md.append("")

    if sources:
        md.append("## Original source")
        md.append("")
        md.append("```cpp")
        md.append(_line_numbered(t["source"]))
        md.append("```")
        md.append("")
        md.append("## Split source — one sub-expression per line, self-describing")
        md.append("")
        md.append("```cpp")
        md.append(split_src.rstrip())
        md.append("```")
        md.append("")

    md += _caveats(t, None, aligned, [], diff=False)

    data = {
        "schema": "lineinfo-split/explain@1",
        "mode": "single",
        "arch": arch, "grid": list(grid), "block": list(block),
        "kernel": kernel,
        "verdict": _verdict_single(t, anomalies),
        "deadlock": t.get("deadlock", False),
        "anomalies": anomalies,
        "frontier": frontier,
        "dependency_chain": chain,
        "aligned": aligned,
        "captured": t["captured"],
    }
    if flow is not None:
        data["flow"] = {
            "available": True, "function": fn_key,
            "n_blocks": len(flow.get("blocks") or []),
            "loop_headers": [b["id"] for b in (flow.get("blocks") or [])
                             if b.get("loop_header")],
            "dataflow_mode": (flow.get("validation") or {}).get("dataflow_mode"),
            "flags": flow.get("flags") or {},
        }
    else:
        data["flow"] = {"available": False, "reason": layer_reason}
    lat_path = (latency or {}).get("path") if latency else None
    if lat_path and lat_path.get("resolved"):
        cp = lat_path.get("critical_path") or {}
        data["latency"] = {
            "available": True, "function": fn_key, "resolved": True,
            "span": cp.get("span"), "stall_cy": cp.get("stall_cy"),
            "wait_by_class": cp.get("wait_by_class"),
            "isolated_sum_end_issue": lat_path.get("isolated_sum_end_issue"),
            "classes_source": latency.get("classes_source"),
        }
    elif latency is not None:
        data["latency"] = {"available": True, "function": fn_key, "resolved": False,
                           "reason": ("no validated executed-path"
                                      if not lat_path else "path not resolved")}
    else:
        data["latency"] = {"available": False, "reason": layer_reason}
    return {"markdown": "\n".join(md), "data": data}


def explain(path: str, against: Optional[str] = None,
            kernel: Optional[str] = None, against_kernel: Optional[str] = None,
            arch: Optional[str] = None, grid=(1, 1, 1), block=(32, 1, 1),
            timeout: float = 5.0, trace_kw: Optional[dict] = None) -> dict:
    """Single-trace or reference-comparison bundle -> {"markdown", "data"} or {"error", ...}.

    Kernels default to each file's sole __global__; ``arch`` None resolves like the CLI's
    --arch from the boundary's live catalog. ``trace_kw`` reaches every run_trace, so both
    sides trace the same inputs."""
    from .gdb_validate import list_kernels

    def _arch():
        if arch is not None:
            return arch, None
        from . import arch_resolve
        try:
            return arch_resolve.resolve(
                None, gpu_type=(trace_kw or {}).get("gpu_type"),
                live=True).arch, None
        except arch_resolve.ArchUnresolved as e:
            return None, {"error": f"no arch: {e}"}

    def _pick(p, k, tag):
        if k:
            return k
        ks = list_kernels(p)
        if not ks:
            return None
        if len(ks) > 1:
            return {"__ambiguous__": ks, "tag": tag, "path": p}
        return ks[0]

    k = _pick(path, kernel, "kernel")
    if k is None:
        return {"error": f"no __global__ kernels found in {path}"}
    if isinstance(k, dict):
        return {"error": f"{path}: multiple kernels {k['__ambiguous__']}; pass --kernel"}

    if against is None:
        arch, bad = _arch()
        if bad is not None:
            return bad
        return build_single_bundle(path, k, arch, grid, block, timeout,
                                   trace_kw)

    bk = _pick(against, against_kernel, "against-kernel")
    if bk is None:
        return {"error": f"no __global__ kernels found in {against}"}
    if isinstance(bk, dict):
        return {"error": f"{against}: multiple kernels {bk['__ambiguous__']}; "
                         "pass --against-kernel"}
    arch, bad = _arch()
    if bad is not None:
        return bad
    # --against is the reference (A); the positional source is under test (B).
    return build_diff_bundle(against, bk, path, k, arch, grid, block, timeout,
                             trace_kw)

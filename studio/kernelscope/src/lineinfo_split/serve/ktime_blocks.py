"""``points.sass_blocks: true`` for ``POST /api/ktime`` (docs/KTIME_PLAN.md D2.3):
time every ``__sass__`` block of the timed build, entry to exit.

The engine takes only explicit spans, so the serve resolves ``true`` from two
producer-stamped facts: the artifact's ``inline_sass.spans`` (each block's brace
lines in original line numbers, with the split->original line maps) and the
timed cubin's own line table. A row belongs to block ``k`` when its line maps
strictly inside ``k``'s braces (app.js ``inlineSassSpanHas``); each maximal run of
such rows is one instance. A build whose rows name no block refuses by name.

The marker twin holds no block: patch 0 of an inline-SASS build, and any edit
without an inline-SASS apply on its ``based_on`` chain, has the marker loop where
the block's rows would be (:func:`twin_why`), so nothing inside a block is timed.

Every block owed (the apply's ``bind_report.instances`` for the timed function,
else every block of the artifact) gets its spans or a ``{block, label, lines,
why}`` entry the card shows as not timed. A block whose runs do not match the
bound instances is listed whole, never timed in pieces.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from .. import versions

SASS_BLOCKS_ALL = True


def _blocks_by_base(spans: dict, ids: Optional[dict] = None
                    ) -> Tuple[dict, List[Tuple[int, str, int, int]]]:
    """``{basename: [(k, brace, close)]}`` plus the flat list. ``k`` is the
    manifest id from ``inline_sass.span_ids`` (``__sass__`` and
    ``__trace_diff__`` share one source-order space across files); older
    artifacts number spans in file then source order."""
    by_base: dict = {}
    flat = []
    k = 0
    for label, pairs in spans.items():
        base = os.path.basename(str(label))
        known = (ids or {}).get(label)
        if not (isinstance(known, list) and len(known) == len(pairs or [])
                and all(isinstance(x, int) and not isinstance(x, bool)
                        for x in known)):
            known = None
        for j, pr in enumerate(pairs or []):
            try:
                a, b = int(pr[0]), int(pr[1])
            except (TypeError, ValueError, IndexError):
                continue
            kid = known[j] if known is not None else k
            by_base.setdefault(base, []).append((kid, a, b))
            flat.append((kid, base, a, b))
            k += 1
    return by_base, flat


def _edge_rows(info: dict) -> Dict[int, int]:
    """``{block id: line}`` for blocks with a row on a brace line (``inline_sass.span_edges``)."""
    out: Dict[int, int] = {}
    spans = info.get("spans") or {}
    ids = info.get("span_ids") or {}
    for label, edges in (info.get("span_edges") or {}).items():
        known = ids.get(label)
        n = len(spans.get(label) or [])
        if not isinstance(edges, list) or len(edges) != n:
            continue
        for j, ln in enumerate(edges):
            if isinstance(ln, int) and not isinstance(ln, bool):
                kid = known[j] if isinstance(known, list) and len(known) == n \
                    else None
                if kid is not None:
                    out[kid] = ln
    return out


def _n(k: int, word: str) -> str:
    return f"{k} {word}" + ("" if k == 1 else "s")


# the one patch kind whose cubin holds a block's own rows (run.py
# ``_INLINE_SASS_KIND``); every other kind keeps what lies beneath
_APPLY_KIND = "inline-sass"

_TIME_THE_APPLY = ("time the patched build (the inline-SASS apply), not the "
                   "marker twin")


def apply_beneath(patches: Optional[dict], pid: int
                  ) -> Tuple[Optional[int], Optional[str]]:
    """``(apply_id, None)`` for the inline-SASS apply on ``pid``'s ``based_on``
    chain, or ``(None, why)`` when the chain reaches the original cubin without
    one or cannot be walked. The one "is this the marker twin" walk, shared with
    the SASS edits, reschedule and run gate (serve/edit_base.py)."""
    recs = patches.get("patches") if isinstance(patches, dict) else None
    if not isinstance(recs, dict):
        recs = {}
    loop = (" at a __sass__ block's lines are the block or the marker loop "
            "standing in for it: nothing inside a block is timed there")
    seen = set()
    cur = pid
    while True:
        if isinstance(cur, bool) or not isinstance(cur, int) or cur < 0:
            return None, (f"patch {pid}'s history names no parent patch "
                          f"(based_on {cur!r}), so nothing says whether its "
                          "rows" + loop)
        if cur == 0:
            if pid == 0:
                return None, ("the original cubin is the marker twin: its "
                              "rows at a __sass__ block's lines are the "
                              "marker loop standing in for the block, not "
                              "the block: " + _TIME_THE_APPLY)
            return None, (f"patch {pid} is an edit of the marker twin (no "
                          "inline-SASS apply beneath it): its rows at a "
                          "__sass__ block's lines are the marker loop "
                          "standing in for the block, not the block: "
                          + _TIME_THE_APPLY)
        if cur in seen:
            return None, (f"patch {pid}'s history loops at p{cur}, so "
                          "nothing says whether its rows" + loop)
        seen.add(cur)
        rec = recs.get(str(cur))
        if not isinstance(rec, dict):
            where = ("has no record" if cur == pid else
                     f"stands on p{cur}, which has no record")
            return None, (f"patch {pid} {where}, so nothing says whether "
                          "its rows" + loop)
        if rec.get("kind") == _APPLY_KIND:
            return cur, None
        cur = rec.get("based_on")


def _apply_record(patches: Optional[dict], pid: int
                  ) -> Tuple[Optional[dict], Optional[str]]:
    """``(record, None)`` of :func:`apply_beneath`'s apply, or ``(None, why)``."""
    aid, why = apply_beneath(patches, pid)
    if aid is None:
        return None, why
    return patches["patches"][str(aid)], None


def twin_why(patches: Optional[dict], pid: int) -> Optional[str]:
    """Why nothing inside a block can be timed at ``pid`` (no apply beneath:
    the marker twin or an edit of it), or None. Shared by the capture, the
    in-block marks (serve/ktime_marks.py) and :func:`owed_blocks`."""
    return _apply_record(patches, pid)[1]


def owed_blocks(patches: Optional[dict], pid: int
                ) -> Optional[Dict[str, Dict[int, int]]]:
    """``{function: {block: instances}}`` the apply under ``pid`` bound; ``{}``
    when no apply lies beneath, None for an apply older than bind reports
    (every block counts). Read by the capture and the launch pane's count."""
    rec, _why = _apply_record(patches, pid)
    if rec is None:
        return {}
    rep = rec.get("bind_report")
    inst = rep.get("instances") if isinstance(rep, dict) else None
    if not isinstance(inst, list):
        return None
    out: Dict[str, Dict[int, int]] = {}
    for it in inst:
        if not isinstance(it, dict):
            continue
        fn, k = it.get("function"), it.get("block")
        if isinstance(fn, str) and isinstance(k, int) \
                and not isinstance(k, bool):
            per = out.setdefault(fn, {})
            per[k] = per.get(k, 0) + 1
    return out


def declared_blocks(patches: Optional[dict], pid: int, function: str
                    ) -> Optional[Dict[int, int]]:
    """``{block: instances}`` owed for ``function`` (:func:`owed_blocks`),
    ``{}`` for none, None for an apply older than bind reports."""
    owed = owed_blocks(patches, pid)
    return None if owed is None else dict(owed.get(function, {}))


def dropped_lines(patches: Optional[dict], pid: int, function: str) -> Dict[int, List[List[Tuple[int, int]]]]:
    """``{block: [[(first, last)]]}``: the lines the preprocessor dropped from each copy, in row order, of a block
    the apply under ``pid`` bound in ``function`` (docs/INLINE_SASS.md §27). Only blocks that lost a line."""
    rec, _why = _apply_record(patches, pid)
    rep = (rec or {}).get("bind_report")
    out: Dict[int, List[List[Tuple[int, int]]]] = {}
    for it in (rep.get("instances") if isinstance(rep, dict) else None) or ():
        if isinstance(it, dict) and it.get("function") == function:
            spans = [(first, last) for first, last in it.get("dropped_lines") or ()]
            out.setdefault(it.get("block"), []).append(spans)
    return {block: copies for block, copies in out.items() if any(copies)}


def declared_rows(patches: Optional[dict], pid: int, function: str
                  ) -> Dict[int, List[Dict[Tuple[int, str], int]]]:
    """``{block: [{(source line, opcode): rows}]}``: per instance the apply ``pid`` bound in
    ``function``, how many of the instance's own rows carry each line and opcode (the bind
    report's ``rows[]``; a glue row carries no line). Only for the apply itself, whose rows the
    report describes: an edit stacked on it may hold other rows. A block with an instance whose
    report lists no rows (an older apply) is left out. Read by :func:`own_runs`."""
    aid, _why = apply_beneath(patches, pid)
    if aid is None or aid != pid:
        return {}
    rep = patches["patches"][str(aid)].get("bind_report")
    inst = rep.get("instances") if isinstance(rep, dict) else None
    out: Dict[int, List[Dict[Tuple[int, str], int]]] = {}
    unlisted = set()
    for it in inst if isinstance(inst, list) else ():
        if not isinstance(it, dict) or it.get("function") != function:
            continue
        k, rows = it.get("block"), it.get("rows")
        if not isinstance(k, int) or isinstance(k, bool):
            continue
        if not isinstance(rows, list) or not rows:
            unlisted.add(k)
            continue
        have: Dict[Tuple[int, str], int] = {}
        for r in rows:
            ln = r.get("source_line") if isinstance(r, dict) else None
            if isinstance(ln, int) and not isinstance(ln, bool):
                key = (ln, _opcode(r.get("sass")))
                have[key] = have.get(key, 0) + 1
        out.setdefault(k, []).append(have)
    for k in unlisted:
        out.pop(k, None)
    return out


def own_runs(ctx: dict, k: int, bound: Optional[int],
             own: Optional[Dict[int, List[Dict[Tuple[int, str], int]]]]
             ) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Block ``k``'s runs ``[(first, last)]`` (:func:`block_runs`) and the rows left out of them.

    The compiler's own rows of the marker twin keep the block's lines where the patch leaves
    them, outside the patched region (an ``in()`` binder's feed hoisted out of the marker loop,
    say), so the line table can show more runs than the patch bound instances. Then, on the
    apply itself (``own``, :func:`declared_rows`), a run is an instance when it holds each of
    the instance's rows (line and opcode) and nothing else but NOPs, the scheduler's pads,
    which no report lists. The other runs are left out, only when each bound instance has a
    run of its own, no run could be two different instances, no run left out shares a line
    and opcode with an instance, and no instance is NOPs alone. A run is kept or left out whole, never cut. Otherwise
    the runs stay as the line table shows them, and :func:`instances_why` judges them."""
    found = [(f, last) for kk, f, last in ctx["runs"] if kk == k]
    want = (own or {}).get(k)
    if not bound or len(found) == bound or not want or len(want) != bound:
        return found, []
    shapes = _report_shapes(ctx, k, want)
    if shapes is None:
        return found, []
    # every row the report lists, an authored NOP too: a left-out run holding one may be a
    # fragment of the instance
    theirs = {key for shape in shapes for key, _n in shape}
    hits: Dict[Tuple[int, int], tuple] = {}
    left: List[int] = []
    for f, last in found:
        have = _run_rows(ctx, f, last)
        fits = [shape for shape in shapes if _fits(have, shape)]
        if len(fits) > 1:
            return found, []
        if fits:
            hits[(f, last)] = fits[0]
        elif any(key in theirs for key in have):
            return found, []            # it may be an instance the report no longer describes
        else:
            left.extend(range(f, last + 1))
    got: Dict[tuple, int] = {}
    for shape in hits.values():
        got[shape] = got.get(shape, 0) + 1
    if got != shapes:
        return found, []
    return [run for run in found if run in hits], left


def reported_runs(ctx: dict, k: int, found: List[Tuple[int, int]],
                  own: Optional[Dict[int, List[Dict[Tuple[int, str], int]]]]
                  ) -> set:
    """#4994: the runs of ``found`` (block ``k``'s, from :func:`own_runs`) whose rows are exactly
    one instance's rows in the apply's bind report (``own``, :func:`declared_rows`), by line
    and opcode, plus NOPs: own_runs' own test. Only their spans are the person's own code, so
    only they earn the NOP workaround (:func:`mark_served`). A block with no report, or one
    whose report cannot tell its instances (:func:`_report_shapes`), has none (when
    the run count equals the bound instances, own_runs keeps the line table's runs unchecked,
    and a run can then hold compiler feed code with a branch of its own)."""
    want = (own or {}).get(k)
    shapes = _report_shapes(ctx, k, want) if want else None
    if shapes is None:
        return set()
    return {(f, last) for f, last in found
            if any(_fits(_run_rows(ctx, f, last), shape) for shape in shapes)}


def _report_shapes(ctx: dict, k: int, want: List[Dict[Tuple[int, str], int]]
                   ) -> Optional[Dict[tuple, int]]:
    """``{shape: instances}`` of block ``k``'s bind report ``want`` (:func:`declared_rows`), a
    shape being an instance's sorted ``((line, opcode), n)`` rows inside the block's braces;
    None when the block has no braces in the line table, an instance has no row inside them,
    or an instance is NOPs alone, which cannot be told from the scheduler's pads or the twin's
    NOPs."""
    ab = next(((a, b) for kk, _base, a, b in ctx["flat"] if kk == k), None)
    if ab is None:
        return None
    shapes: Dict[tuple, int] = {}
    for rows in want:
        # only a line inside the braces is in a run; a row elsewhere would split the instance
        shape = tuple(sorted((key, n) for key, n in rows.items() if ab[0] < key[0] < ab[1]))
        if not shape or all(key[1] == "NOP" for key, _n in shape):
            return None
        shapes[shape] = shapes.get(shape, 0) + 1
    return shapes


def _run_rows(ctx: dict, f: int, last: int) -> Dict[Tuple[int, str], int]:
    """``{(line, opcode): rows}`` of rows ``f..last``."""
    have: Dict[Tuple[int, str], int] = {}
    for i in range(f, last + 1):
        key = (ctx["line_of"][i], _opcode(ctx["text_of"].get(i)))
        have[key] = have.get(key, 0) + 1
    return have


def _fits(have: Dict[Tuple[int, str], int], shape: tuple) -> bool:
    """Does a run with rows ``have`` hold each of ``shape``'s rows and nothing else but NOPs?"""
    want = dict(shape)
    return (all(have.get(key, 0) >= n for key, n in shape)
            and all(key[1] == "NOP" for key, n in have.items() if n > want.get(key, 0)))


def _opcode(text: Optional[str]) -> str:
    """A row's opcode root (``@!P0 BRA ...`` -> ``BRA``, ``IMAD.WIDE`` -> ``IMAD``)."""
    parts = (text or "").split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].split(".")[0].rstrip(";") if parts else ""


def owed_summary(pj: dict) -> dict:
    """``GET /api/patches`` ``sass_blocks`` for the active patch, from
    :func:`owed_blocks`, so the pane never offers a capture the serve refuses.
    ``owed: {}`` means no apply beneath (nothing offered); ``owed: null`` an apply
    older than bind reports (every block counts). Block ids are JSON keys."""
    stack = pj.get("stack") if isinstance(pj, dict) else None
    pid = stack[-1] if isinstance(stack, list) and stack else 0
    owed = owed_blocks(pj, pid)
    return {"patch_id": pid,
            "owed": None if owed is None else {
                fn: {str(k): n for k, n in sorted(per.items())}
                for fn, per in sorted(owed.items())}}


def line_join_at(art: dict):
    """``(at, dup)``: ``at(basename, line)`` -> (basename, original line) or None
    for a compiler-reported location, via :func:`line_join`'s maps."""
    files = [f for f in (art.get("files") or []) if isinstance(f, dict)]
    bases = [os.path.basename(str(f.get("path") or "")) for f in files]
    dup = frozenset(b for b in bases if b and bases.count(b) > 1)
    from ..pipeline import build_line_src
    from ..pipeline_rows import cubin_lines_are_nvccs, split_lines_of
    line_src = build_line_src(files, dup)
    if cubin_lines_are_nvccs(art):
        # a quick build's cubin carries nvcc's lines: each is its own original line
        line_src = {key: (key[1], split) for key, split in split_lines_of(line_src).items()}

    def at(file, line):
        if not file or line is None or file in dup:
            return None
        hit = line_src.get((file, line))
        return None if hit is None else (file, int(hit[0]))
    return at, dup


def line_join(art: dict):
    """``(orig, dup)``: ``orig(row)`` -> (basename, original line) or None via
    ``pipeline.build_line_src`` (the SASS pane's join); ``dup`` holds basenames
    two files share, whose rows cannot be placed."""
    at, dup = line_join_at(art)

    def orig(r):
        return at(getattr(r, "file", None), getattr(r, "line", None))
    return orig, dup


def block_runs(art: dict, insns: list, function: str):
    """``(ctx, None)`` or ``(None, why)``: runs of consecutive rows of
    ``function`` inside one block's braces. ``ctx`` has ``rows``, ``runs``
    (``[k, first_idx, last_idx]``), ``flat`` (``(k, base, brace, close)``),
    ``edge_rows``, ``orig``, ``line_of`` and ``text_of`` (each run row's original line
    and text). Shared with the in-block marks."""
    info = art.get("inline_sass") if isinstance(art, dict) else None
    spans = (info or {}).get("spans") if isinstance(info, dict) else None
    if not isinstance(spans, dict) or not any(spans.values()):
        return None, ("this kernel has no __sass__ blocks: its artifact "
                      "carries no inline_sass.spans (build a kernel with a "
                      "__sass__ block, or an older artifact: rebuild it)")
    by_base, flat = _blocks_by_base(spans, info.get("span_ids"))
    orig, _dup = line_join(art)
    rows = [r for r in insns
            if getattr(r, "func", None) == function
            and getattr(r, "label", None) is None
            and getattr(r, "idx", -1) >= 0]
    rows.sort(key=lambda r: r.idx)
    if not rows:
        return None, (f"the timed cubin has no function {function!r}")

    def block_of(o) -> Optional[int]:
        if o is None:
            return None
        for k, a, b in by_base.get(o[0], ()):
            if a < o[1] < b:
                return k
        return None

    runs: List[list] = []       # [k, first_row, last_row]
    line_of: Dict[int, int] = {}
    text_of: Dict[int, Optional[str]] = {}
    for r in rows:
        o = orig(r)
        k = block_of(o)
        if k is None:
            continue
        line_of[r.idx] = o[1]
        text_of[r.idx] = getattr(r, "sass", None)
        if runs and runs[-1][0] == k and runs[-1][2] + 1 == r.idx:
            runs[-1][2] = r.idx
        else:
            runs.append([k, r.idx, r.idx])
    return {"rows": rows, "runs": runs, "flat": flat,
            "edge_rows": _edge_rows(info), "orig": orig, "line_of": line_of,
            "text_of": text_of}, None


def instances_why(found: list, bound: Optional[int], ab, edge_line
                  ) -> Optional[str]:
    """Why block ``k``'s runs (``found``) are not its ``bound`` instances
    (None: no apply to hold it to), or None. ``ab`` is its brace lines,
    ``edge_line`` a row on one. Shared by spans and in-block marks."""
    if ab is None:
        return ("the artifact names no source lines for it "
                "(inline_sass.spans), so its rows cannot be found")
    if edge_line is not None:
        # never count a brace line: its rows are glue as much as body
        return (f"an instruction sits on line {edge_line}, the line of "
                "the block's '{' or '}', which its binder glue shares: the "
                "line table cannot tell that row from the glue, so the "
                "span would leave it out. Put every row on a line of its "
                "own (the braces on lines without SASS)")
    if not found:
        return ("no row of this kernel in the timed build carries a "
                f"line inside its braces (lines {ab[0]}–{ab[1]}): "
                + (f"the patch bound {_n(bound, 'instance')} here, but "
                   "the line table does not show where"
                   if bound is not None else
                   "the line table lost it, or it is another kernel's "
                   "block"))
    if bound == 0:
        return ("the patch bound no instance of it in this kernel, "
                f"yet {_n(len(found), 'run')} of its rows carry the "
                "block's lines: they are not its patched rows, so none "
                "is timed")
    if bound is not None and bound != len(found):
        return (f"the patch bound {_n(bound, 'instance')} of it in "
                "this kernel, but the timed build's line table shows "
                f"{_n(len(found), 'run')} of its rows: its instances "
                "cannot be told apart, so none is timed")
    return None


def block_spans(art: dict, insns: list, function: str,
                declared: Optional[Dict[int, int]] = None, *,
                twin: Optional[str] = None,
                own: Optional[Dict[int, List[Dict[int, int]]]] = None
                ) -> Tuple[Optional[list], Optional[str]]:
    """``(spans, None)`` (the ``points.sass_blocks`` list for ``function``) or
    ``(None, why)``. ``declared`` is :func:`declared_blocks` (None: every
    artifact block); ``twin`` is :func:`twin_why` of the timed patch; ``own`` is
    :func:`declared_rows` (:func:`own_runs`). Every declared block gets spans or a
    ``{block, label, lines, why}`` entry. Pure."""
    spans, why, _served = served_block_spans(art, insns, function, declared, twin=twin,
                                             own=own)
    return spans, why


def served_block_spans(art: dict, insns: list, function: str,
                       declared: Optional[Dict[int, int]] = None, *,
                       twin: Optional[str] = None,
                       own: Optional[Dict[int, List[Dict[int, int]]]] = None
                       ) -> Tuple[Optional[list], Optional[str], tuple]:
    """:func:`block_spans`' ``(spans, why)`` and the indices in ``spans`` of the timed spans
    whose rows :func:`reported_runs` found to be exactly one instance's rows in the bind report
   , the only ones :func:`mark_served` marks; ``()`` with a ``why``."""
    served: List[int] = []
    ctx, why = block_runs(art, insns, function)
    if ctx is None:
        return None, why, ()
    rows, runs, flat = ctx["rows"], ctx["runs"], ctx["flat"]
    edge_rows = ctx["edge_rows"]
    if not runs and twin is None and declared is not None and not declared:
        return None, (f"no __sass__ block is in {function!r}: the inline-SASS "
                      "apply bound this file's blocks in other kernels"), ()
    if not runs:
        return None, (f"no instruction of {function!r} in the timed build "
                      "lies inside a __sass__ block: " + _TIME_THE_APPLY
                      + "; a line table the patch could not rewrite says so "
                      "in its report"), ()
    if twin is not None:
        return None, twin, ()
    addr = {r.idx: r.addr for r in rows}
    row0 = rows[0].idx          # the entry stamp's row: no span starts there
    lines = {k: (a, b) for k, _base, a, b in flat}
    by_k = {k for k, _f, _last in runs}
    owed = sorted(declared) if declared is not None else sorted(lines)
    out = []
    missing = []
    for k in sorted(set(owed) | by_k):
        bound = None if declared is None else declared.get(k, 0)
        found, _left = own_runs(ctx, k, bound, own)
        ab = lines.get(k)
        why = instances_why(found, bound, ab, edge_rows.get(k))
        if why is not None:
            # no function name: a mangled C++ name would crowd out the reason
            out.append({"block": k, "label": f"block {k}",
                        **({"lines": list(ab)} if ab else {}), "why": why})
            missing.append(f"block {k}: {why}")
            continue
        a, b = ab
        reported = reported_runs(ctx, k, found, own)
        for i, (f, last) in enumerate(found):
            label = f"block {k}" + (f" · {i + 1}/{len(found)}"
                                    if len(found) > 1 else "")
            if f == row0:
                # the planner refuses a span on row 0
                why = ("its first row is the kernel's first row, where the "
                       "entry stamp sits: no clock read can sit before it "
                       "(the kernel's own time, entry to exit, covers it)")
                out.append({"block": k, "label": label, "lines": [a, b],
                            "why": why})
                missing.append(f"{label}: {why}")
                continue
            if (f, last) in reported:
                served.append(len(out))
            out.append({"first": "0x%x" % addr[f],
                        "last": "0x%x" % addr[last],
                        "block": k, "label": label, "lines": [a, b]})
    if not any("why" not in e for e in out):
        return None, (f"no block of {function!r} can be timed: "
                      + "; ".join(missing)), ()
    from ..ktime.select import MAX_SASS_SPANS
    if len(out) > MAX_SASS_SPANS:
        # the engine's cap: cutting here would claim blocks never timed
        return None, (f"{function!r} has {len(out)} __sass__ block "
                      f"instances; ktime times at most {MAX_SASS_SPANS} "
                      "spans in one capture: name the ones to time "
                      "(points.sass_blocks as a list)"), ()
    return out, None, tuple(served)


def asks_every_block(body: dict) -> bool:
    """Whether the request says ``points.sass_blocks: true``, the spelling this serve expands from
    the build's own blocks (:func:`expand_request`)."""
    pts = body.get("points")
    return isinstance(pts, dict) and pts.get("sass_blocks") is SASS_BLOCKS_ALL


def mark_served(selection, served: tuple):
    """#4994: ``selection`` with the SassSpans at indices ``served`` marked ``served``: the
    spans :func:`expand_request` wrote for ``points.sass_blocks: true`` whose rows are exactly
    one instance's rows in the bind report (:func:`reported_runs`), so the person's own code.
    Only such spans earn the NOP workaround (ktime/points.py:_mark_nop_fix), and no request key
    can set the mark, since parse_sass_spans refuses a key it does not know. The build memo
    keys the mark apart (ktime/select.py:Selection.memo_echo)."""
    if not served:
        return selection
    return replace(selection, sass_blocks=tuple(replace(sp, served=True) if i in served else sp
                                                for i, sp in enumerate(selection.sass_blocks)))


def expand_request(cfg, name: str, body: dict, cubin_path: str, *,
                   patches: Optional[dict] = None, pid: int = 0
                   ) -> Tuple[dict, Optional[str]]:
    """``(body, None)`` with ``points.sass_blocks: true`` replaced by explicit
    spans, or ``(body, why)``; other requests come back untouched. ``patches``
    and ``pid`` say which blocks are owed (:func:`declared_blocks`)."""
    body, why, _served = expand_served(cfg, name, body, cubin_path, patches=patches, pid=pid)
    return body, why


def expand_served(cfg, name: str, body: dict, cubin_path: str, *,
                  patches: Optional[dict] = None, pid: int = 0
                  ) -> Tuple[dict, Optional[str], tuple]:
    """:func:`expand_request`'s ``(body, why)`` and ``served``, the indices of the spans
    :func:`mark_served` marks: ``()`` with a ``why`` or for any other request."""
    if not asks_every_block(body):
        return body, None, ()
    pts = body["points"]
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return body, "points.sass_blocks needs 'function' (the kernel symbol)", ()
    try:
        art = versions.read_artifact(cfg.data_dir, name)
    except (OSError, ValueError) as e:
        return body, (f"points.sass_blocks: cannot read the artifact "
                      f"{name}.json ({type(e).__name__}); rebuild the kernel"), ()
    from .. import nvtools
    try:
        insns = nvtools.disasm(cubin_path)
    except Exception as e:
        return body, (f"points.sass_blocks: cannot disassemble the timed "
                      f"cubin with its line table: {type(e).__name__}: {e}"), ()
    twin = twin_why(patches, pid)
    spans, why, served = served_block_spans(
        art, insns, function, None if twin else declared_blocks(patches, pid, function),
        twin=twin, own=None if twin else declared_rows(patches, pid, function))
    if why is not None:
        return body, "points.sass_blocks: " + why, ()
    return dict(body, points=dict(pts, sass_blocks=spans)), None, served

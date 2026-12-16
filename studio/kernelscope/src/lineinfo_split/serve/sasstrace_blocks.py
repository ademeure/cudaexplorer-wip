"""``sass_blocks`` for ``POST /api/sass_trace`` (docs/SASS_TRACE.md §3c): record only the rows of the
kernel's ``__sass__`` blocks.

A block's rows are exactly the rows the inline-SASS apply wrote for it: its bind report lists each
instance's rows in order, each with its opcode and, for an authored row, its source line, and the traced
cubin must hold each instance as one run of exactly those rows (a NOP between two of them is the
scheduler's pad and joins the run). Line numbers alone are not trusted: a row on a brace's line would be
left out, and a compiler feeder carrying a line inside the braces would be taken in. A block whose
instances cannot all be found that way, exactly once each, is listed with its reason and not recorded,
never recorded in pieces. A trace has no entry stamp and no cap on spans, so unlike a ktime span a block
on row 0 is recorded, and so is every instance of a block in an unrolled loop.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .. import versions
from . import ktime_blocks as _kb

SASS_BLOCKS_WORDS = ("'sass_blocks' must be true (every __sass__ block of the function) or a list of "
                     "distinct block ids (the inline SASS manifest's block numbers, from 0)")

Want = List[Tuple[Optional[int], str]]


def validate(value) -> Tuple[Any, Optional[str]]:
    """``sass_blocks`` -> ``(True | [ids], None)``, ``(None, None)`` when absent or false, or
    ``(None, why)``."""
    if value is None or value is False:
        return None, None
    if value is True:
        return True, None
    if (isinstance(value, list) and value and len(set(value)) == len(value)
            and all(isinstance(k, int) and not isinstance(k, bool) and k >= 0 for k in value)):
        return sorted(value), None
    return None, SASS_BLOCKS_WORDS


def _numbered(rows: list, symbol: str) -> Optional[str]:
    """Why the line table's rows cannot name the trace's rows, or None. The trace numbers a function's
    rows from 0, one per 16-byte instruction; a listing that does not would map a block onto other rows."""
    for i, r in enumerate(rows):
        if r.idx != i or r.addr != 16 * i:
            return (f"the line table's row {i} of {symbol!r} is numbered {r.idx} at offset {r.addr:#x}, "
                    "so its rows cannot be matched to the trace's")
    return None


def _wants(instances: Iterable, symbol: str, xlate: Optional[Dict[int, Any]] = None
           ) -> Tuple[Dict[int, List[Want]], Dict[int, str]]:
    """From a bind report's ``instances``: ``{block: [rows per instance]}`` the apply wrote in ``symbol``,
    each row ``(compiled line or None for glue, opcode root)``, and ``{block: why}`` for the blocks whose
    rows cannot be proven. The report holds an authored row's line in the marked file; the apply wrote
    the first line ``xlate[block]`` maps it to (inline_sass/patch.py ``_rows_of``, the split file's line
    map), so the match uses that line. A block's ``xlate`` is None for identity and False when its file's
    basename is shared, which the map cannot tell apart."""
    wants: Dict[int, List[Want]] = {}
    unproven: Dict[int, str] = {}
    for it in instances or ():
        if not isinstance(it, dict) or it.get("function") != symbol:
            continue
        k = it.get("block")
        if not isinstance(k, int) or isinstance(k, bool):
            continue
        rows = it.get("rows")
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            unproven[k] = ("the apply's report lists no rows for one of its instances (an older apply), "
                           "so its rows cannot be proven: apply it again")
            continue
        tr = (xlate or {}).get(k)
        if tr is False:
            unproven[k] = ("its file's name is shared by another file of the build, so its lines cannot "
                           "be told apart in the compiled line table")
            continue
        want: Want = []
        for r in rows:
            ln = r.get("source_line")
            ln = ln if isinstance(ln, int) and not isinstance(ln, bool) else None
            if ln is not None and tr is not None:
                got = tr.get(ln)
                got = (got,) if isinstance(got, int) else got
                if not got:
                    unproven[k] = (f"its line {ln} has no line in the compiled file, so its rows cannot "
                                   "be found: rebuild the kernel")
                    break
                ln = int(got[0])
            want.append((ln, _kb._opcode(r.get("sass"))))
        else:
            wants.setdefault(k, []).append(want)
    for k in unproven:
        wants.pop(k, None)
    return wants, unproven


def _runs_of(rows: list, want: Want) -> List[Tuple[int, int]]:
    """Every ``[lo, hi)`` run of the function's ``rows`` that is exactly ``want``: row j has the j-th
    wanted opcode and, for an authored row, its line; a NOP between two wanted rows is a pad."""
    out = []
    roots = [_kb._opcode(r.sass) for r in rows]
    for s in range(len(rows)):
        i, j = s, 0
        while i < len(rows) and j < len(want):
            line, root = want[j]
            if roots[i] == root and (line is None or rows[i].line == line):
                i, j = i + 1, j + 1
            elif j > 0 and roots[i] == "NOP":
                i += 1
            else:
                break
        if j == len(want):
            out.append((s, i))
    return out


def _match(rows: list, symbol: str, wants: Dict[int, List[Want]], unproven: Dict[int, str], ask,
           lines: Dict[int, Tuple[int, int]], known: List[int]
           ) -> Tuple[Optional[List[Tuple[int, int]]], Optional[List[dict]], Optional[str]]:
    """:func:`resolve`'s answer once the rows and the apply's instances are read."""
    why = _numbered(rows, symbol)
    if why is not None:
        return None, None, "sass_blocks: " + why
    bound = sorted(set(wants) | set(unproven))
    if ask is True:
        if not bound:
            return None, None, (f"sass_blocks: the inline-SASS apply bound no __sass__ block in "
                                f"{symbol!r}; this file's blocks are in other kernels")
        asked = bound
    else:
        unknown = [k for k in ask if k not in set(known) | set(bound)]
        if unknown:
            return None, None, (f"sass_blocks: block(s) {unknown} are not __sass__ blocks of this "
                                f"kernel (its blocks: {sorted(set(known) | set(bound)) or 'none'})")
        asked = list(ask)
    blocks: List[dict] = []
    spans: List[Tuple[int, int]] = []
    taken: Set[int] = set()
    for k in asked:
        label = {"block": k, "label": f"block {k}", **({"lines": list(lines[k])} if k in lines else {})}
        if k in unproven:
            blocks.append(dict(label, why=unproven[k]))
            continue
        insts = wants.get(k) or []
        if not insts:
            blocks.append(dict(label, why=f"the inline-SASS apply bound no instance of it in {symbol!r}"))
            continue
        found = sorted({run for want in insts for run in _runs_of(rows, want)})
        overlap = any(a[1] > b[0] for a, b in zip(found, found[1:]))
        if len(found) != len(insts) or overlap or any(not _runs_of(rows, w) for w in insts):
            blocks.append(dict(label, why=(
                f"the apply wrote {len(insts)} instance(s) of it, but the traced cubin holds "
                f"{len(found)} run(s) of exactly those rows, so its rows cannot be proven (an edit "
                "on top of the apply may have changed them)")))
            continue
        rows_k = [r for lo, hi in found for r in range(lo, hi)]
        if taken & set(rows_k):
            blocks.append(dict(label, why="its rows are also another asked block's rows"))
            continue
        taken.update(rows_k)
        blocks.append(dict(label, rows=[list(r) for r in found]))
        spans.extend(found)
    if not spans:
        return None, None, (f"sass_blocks: no __sass__ block of {symbol!r} can be traced: "
                            + "; ".join(f"block {b['block']}: {b['why']}" for b in blocks))
    return sorted(spans), blocks, None


def _function_rows(insns: list, symbol: str) -> list:
    return sorted((r for r in insns if getattr(r, "func", None) == symbol
                   and getattr(r, "label", None) is None and getattr(r, "idx", -1) >= 0),
                  key=lambda r: r.idx)


def resolve(data_dir: str, name: str, symbol: str, cubin_path: str, ask, *,
            patches: Optional[dict], pid: int
            ) -> Tuple[Optional[List[Tuple[int, int]]], Optional[List[dict]], Optional[str]]:
    """``(row_spans, blocks, None)`` or ``(None, None, why)``. ``row_spans`` are the ``[lo, hi)`` rows
    to record; ``blocks`` lists each asked block as ``{block, label, lines?, rows: [[lo, hi], ...]}``,
    or ``{block, label, lines?, why}`` when its rows cannot be proven (then it is not recorded).
    ``ask`` is :func:`validate`'s True or block ids. The rows are the inline-SASS apply's beneath
    ``pid`` (its bind report), found in the traced cubin."""
    try:
        art = versions.read_artifact(data_dir, name)
    except (OSError, ValueError) as e:
        return None, None, (f"sass_blocks: cannot read the artifact {name}.json "
                            f"({type(e).__name__}); rebuild the kernel")
    info = art.get("inline_sass") if isinstance(art, dict) else None
    if not isinstance(info, dict) or not isinstance(info.get("spans"), dict) \
            or not any(info["spans"].values()):
        # said before the patch's history, which would call a kernel without blocks a marker twin
        return None, None, ("sass_blocks: this kernel has no __sass__ blocks (its artifact carries "
                            "no inline_sass.spans; an older artifact needs a rebuild)")
    aid, twin = _kb.apply_beneath(patches, pid)
    if aid is None:
        return None, None, "sass_blocks: " + twin
    rep = patches["patches"][str(aid)].get("bind_report")
    insts = rep.get("instances") if isinstance(rep, dict) else None
    if not isinstance(insts, list):
        return None, None, (f"sass_blocks: the inline-SASS apply p{aid} carries no bind report of its "
                            "instances, so which rows it wrote cannot be proven: apply it again")
    from .. import nvtools
    try:
        insns = nvtools.disasm(cubin_path, only=symbol)
    except Exception as e:                  # noqa: BLE001 — named in the refusal
        return None, None, (f"sass_blocks: cannot disassemble the traced cubin: {type(e).__name__}: {e}")
    rows = _function_rows(insns, symbol)
    if not rows:
        return None, None, f"sass_blocks: the traced cubin has no function {symbol!r}"
    _by_base, flat = _kb._blocks_by_base(info["spans"], info.get("span_ids"))
    lines = {k: (a, b) for k, _base, a, b in flat}
    # the apply tagged authored rows through the split file's line map; match through the same map
    from .inline_sass_ops import split_line_translation_of
    by_file = split_line_translation_of(art)
    xlate = {k: by_file.get(base) for k, base, _a, _b in flat}
    wants, unproven = _wants(insts, symbol, xlate)
    return _match(rows, symbol, wants, unproven, ask, lines, sorted(lines))


def report_spans(report: dict, cubin: bytes, insns: list, symbol: str, ask
                 ) -> Tuple[Optional[List[Tuple[int, int]]], Optional[List[dict]], Optional[str]]:
    """The CLI's ``--sass-blocks``: :func:`resolve`'s answer from the ``lineinfo-split inline-sass
    --json`` report of the traced cubin instead of an artifact and its patch history. The report must
    name these bytes (``sha_b``); its ``instances`` list the rows the apply wrote."""
    import hashlib
    if not isinstance(report, dict) or not report.get("ok"):
        return None, None, "sass_blocks: the inline-sass report is not a successful patch's report"
    if report.get("sha_b") != hashlib.sha256(cubin).hexdigest():
        return None, None, ("sass_blocks: the inline-sass report describes other bytes (its sha_b is "
                            f"{str(report.get('sha_b'))[:16]}..., not the traced cubin's): pass the report "
                            "written beside this cubin")
    man = report.get("manifest") if isinstance(report.get("manifest"), dict) else {}
    lines = {b["id"]: (b["brace_line"], b["close_line"]) for b in man.get("blocks") or []
             if isinstance(b, dict) and isinstance(b.get("id"), int)
             and isinstance(b.get("brace_line"), int) and isinstance(b.get("close_line"), int)}
    if not isinstance(report.get("instances"), list):
        return None, None, "sass_blocks: the inline-sass report lists no instances of its blocks"
    rows = _function_rows(insns, symbol)
    if not rows:
        return None, None, f"sass_blocks: the traced cubin has no function {symbol!r}"
    # the CLI's apply is given no line translation, so the rows it wrote carry the report's own lines
    wants, unproven = _wants(report["instances"], symbol)
    return _match(rows, symbol, wants, unproven, ask, lines, sorted(lines))

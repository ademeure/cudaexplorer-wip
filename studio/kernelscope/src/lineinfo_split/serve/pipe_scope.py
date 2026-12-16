"""Resolve source selections and format summaries of shared ``sass_pipe`` results."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from rsi_core import serve_mode
from rsi_core.io import atomic_write_bytes

from .. import pipecells, pipemodel
from ..inline_sass import words
from ..inline_sass.errors import InlineSassError
from . import inline_words_ops, listing_src, pipe_text
from .validate import _OpConfig, refuse

MAX_LOOP_ITERS = 8
MAX_CUSTOM_PERSPECTIVES = 8
DEFAULT_MEM_CYCLES = {"L1": 40, "L2": 300, "DRAM": 700}
TSV_INLINE_MAX_ROWS = 250
TSV_INLINE_MAX_BYTES = 32 * 1024
TSV_PREVIEW_ROWS = 20

WHY_BUCKETS = ("gap", "sb", "unit", "bank", "ctl")
PERSP_TSV_HEADER = "\t".join((
    "perspective", "mem_cycles", "warps", "bank_stall_hides", "loop_iters",
    "total_cy", "ipc", "gap_cy", "sb_cy", "unit_cy", "bank_cy", "ctl_cy",
    "bank_conflicts", "crit_top", "cold_cy", "mw_span", "status", "message",
))
BLOCKS_TSV_HEADER = "\t".join((
    "open_line", "close_line", "instances", "row_lo", "row_hi", "insns",
    "cycles", "ipc", "gap_cy", "sb_cy", "unit_cy", "bank_cy", "ctl_cy",
    "dominant_wait", "bank_conflicts", "crit_top",
))


def _bad(code: str, error: str, hint: Optional[str] = None, **detail) -> Tuple[int, dict]:
    return refuse(400, "request", code, error, hint=hint, detail=detail or None)


def _rows_with_lines(L: listing_src.Listing, label: Optional[str]) -> list:
    """Listing rows formatted for ``words.instance_spans`` with ``idx`` preserved."""
    base = os.path.basename(label) if label else None
    out = []
    for r in L.insns:
        if not isinstance(r, dict) or "label" in r:
            continue
        idx = r.get("idx")
        if not isinstance(idx, int) or isinstance(idx, bool):
            continue
        rfile = r.get("file")
        ln = r.get("src_line")
        if type(ln) is not int or (base and (not isinstance(rfile, str) or os.path.basename(rfile) != base)):
            ln = None
        out.append({"idx": idx, "line": ln, "sass": str(r.get("sass") or ""), "word": 0})
    return out


def source_and_label(cfg, listing, sass_blocks: bool = False):
    """The source text and file label the listing's rows map onto, or a refusal. An explicit base listing is
    never paired with the active patch's source. ``sass_blocks``: the rows must be the ones the active Inline
    SASS build shipped (``ActiveBuild.shipped_refusal``), because the base build and a SASS edit on top of the
    build have no rows on the __sass__ bodies' lines."""
    name = listing.name
    if listing.patch_id or sass_blocks:
        build, refusal = inline_words_ops.active_build(cfg, name)
        if refusal:
            return None, None, refusal
        if (build.based_on.get("patch") or 0) != (listing.patch_id or 0):
            return None, None, _bad("stale_listing", "__sass__ block selectors read the active Inline SASS build's "
                                    "rows: omit patch_id" if sass_blocks else
                                    "source selectors require the active patch or patch_id 0")
        # a SASS edit on an Inline SASS build keeps each address's source line, so a source range would pick the
        # rows the edit moved there: both kinds of selection refuse it
        refusal = build.shipped_refusal(cfg, name, None,
                                        "a __sass__ block selection" if sass_blocks else "a source-line selection",
                                        need_apply=sass_blocks)
        if refusal:
            return None, None, refusal
        return build.source, build.label, None
    apath = listing_src.current_file(cfg.data_dir, name)
    if apath is None:
        return None, None, refuse(404, "request", "unknown_artifact", f"no artifact {name!r} in the data dir")
    from .artifact_parse import load
    try:
        art = load(apath)
    except (OSError, ValueError) as e:
        return None, None, refuse(500, "artifact", "unreadable_artifact", f"artifact {name}.json unreadable: {e}")
    files = [f for f in (art.get("files") or []) if isinstance(f, dict)]
    src = files[0].get("orig_source") if files else art.get("orig_source")
    label = str((files[0].get("path") if files else None) or f"{name}.cu")
    if not isinstance(src, str):
        return None, None, refuse(404, "request", "no_source", f"no source text stored for {name!r}")
    return src, label, None


def covering_section(flow_blocks: Sequence[dict], rlo: int, rhi: int) -> List[int]:
    """Minimal whole-block ``[sec_lo, sec_hi)`` in ``flow_blocks`` covering ``[rlo, rhi)``."""
    hit = [b for b in flow_blocks if b["last"] >= rlo and b["first"] < rhi]
    if not hit:
        lo_b = max((b["first"] for b in flow_blocks if b["first"] <= rlo), default=rlo)
        hi_b = min((b["last"] for b in flow_blocks if b["last"] >= rhi - 1), default=rhi - 1) + 1
        return [lo_b, hi_b]
    return [min(b["first"] for b in hit), max(b["last"] for b in hit) + 1]


def resolve_sass_blocks(cfg: Optional[_OpConfig], name: str, L: listing_src.Listing) -> Tuple[Optional[List[dict]], Optional[Tuple[int, dict]]]:
    """Return all ``__sass__`` blocks in ``name`` with their shipped row spans in ``L``."""
    src, label, err = source_and_label(cfg, L, sass_blocks=True)
    if err is not None:
        return None, err
    assert src is not None and label is not None
    rows = _rows_with_lines(L, label)
    try:
        return words.instance_spans(src, [rows], file_label=label), None
    except InlineSassError as e:                 # a source the scanner cannot read is the caller's to fix, never a 500
        return None, _bad("unreadable", f"the source's __sass__ blocks could not be read: {e}")


def resolve_block_line(cfg: Optional[_OpConfig], name: str, L: listing_src.Listing,
                       block_line: int, instance: int) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """Resolve ``block_line`` (+ ``instance``) onto whole basic-block ``section`` + exact ``rows``."""
    all_blocks, err = resolve_sass_blocks(cfg, name, L)
    if err is not None:
        return None, err
    assert all_blocks is not None
    avail = [[b["open_line"], b["close_line"]] for b in all_blocks]
    blk = next((b for b in all_blocks if b["open_line"] <= block_line <= b["close_line"]), None)
    if blk is None:
        return None, _bad("no_sass_block",
                          f"line {block_line} is not inside any __sass__ block in {name!r}",
                          hint=f"available __sass__ block lines: {avail}" if avail else "no __sass__ blocks in source",
                          available_blocks=avail)
    spans = blk["spans"]
    if not spans:
        return None, _bad("no_shipped_instance",
                          f"__sass__ block [{blk['open_line']}..{blk['close_line']}] has 0 shipped rows in {L.function}",
                          open_line=blk["open_line"], close_line=blk["close_line"])
    if not (0 <= instance < len(spans)):
        return None, _bad("bad_request",
                          f"instance {instance} out of range for __sass__ block "
                          f"[{blk['open_line']}..{blk['close_line']}] ({len(spans)} instances: 0..{len(spans) - 1})",
                          instance_spans=spans)
    rlo, rhi = spans[instance]
    sec = covering_section(L.flow["blocks"], rlo, rhi)
    return {"open_line": blk["open_line"], "close_line": blk["close_line"],
            "instance": instance, "instances": len(spans), "instance_spans": spans,
            "rows": [rlo, rhi], "section": sec}, None


def resolve_src_lines(cfg: Optional[_OpConfig], name: str, L: listing_src.Listing,
                      src_lines: Sequence[int]) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """Resolve inclusive ``[lo, hi]`` source lines onto minimal covering basic-block ``section`` + ``rows``."""
    lo_ln, hi_ln = src_lines
    _, label, err = source_and_label(cfg, L)
    if err:
        return None, err
    rows = _rows_with_lines(L, label)
    matched = [r["idx"] for r in rows if r["line"] is not None and lo_ln <= r["line"] <= hi_ln]
    if not matched:
        present = sorted({r["line"] for r in rows if isinstance(r["line"], int)})
        return None, _bad("no_rows_for_lines",
                          f"no shipped SASS rows match source lines [{lo_ln}, {hi_ln}] in {L.function}",
                          hint=(f"source lines with rows span {present[0]}..{present[-1]}"
                                if present else "no source line numbers on this build"),
                          line_range=[present[0], present[-1]] if present else None)
    rlo, rhi = min(matched), max(matched) + 1
    sec = covering_section(L.flow["blocks"], rlo, rhi)
    return {"src_lines": [lo_ln, hi_ln], "rows": [rlo, rhi], "section": sec}, None


def _why_bucket(word: str) -> str:
    if word.startswith("sb"):
        return "sb"
    return word if word in WHY_BUCKETS else "gap"


def _op_at(res: dict, sass: Sequence[Optional[str]], i: int) -> str:
    ops = res.get("opcodes") or []
    opc = res.get("opc") or []
    if 0 <= i < len(opc) and isinstance(opc[i], int) and 0 <= opc[i] < len(ops):
        return str(ops[opc[i]])
    txt = str(sass[i] or "") if 0 <= i < len(sass) else ""
    toks = txt.split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    return toks[0] if toks else "?"


def summarize_slice(res: dict, sass: Sequence[Optional[str]], lo: int = 0, hi: Optional[int] = None,
                    *, base: int = 0, guard_on: Sequence[int] = (), blockers_limit: int = 5,
                    held=None, start=None) -> dict:
    """Compute cycle span, IPC, wait breakdown, bank conflicts, and top blockers from ``pipemodel``.

    The cycles between two issues are the earlier row's stall count (``gap``) and, past it, the wait that row's
    ``why`` names, so the buckets add up to ``cycles`` and a blocker's ``delta`` is only the time it added. A
    slice that starts at ``start`` (the end of the iteration before it) owes no earlier stall count."""
    n = res.get("n") or 0
    hi = n if hi is None else min(hi, n)
    lo = max(0, lo)
    if held is None:
        held = pipe_text.setters(res, sass, guard_on)
    t_col = res.get("t") or []
    stall_col = res.get("stall") or []
    wait_by = {k: 0 for k in WHY_BUCKETS}
    blockers = []
    issued: List[int] = []
    prev_t, prev_stall = start, 0
    bank_conflicts = 0
    bank_unknown = False
    for i in range(lo, hi):
        t = t_col[i] if i < len(t_col) else -1
        if t is None or t < 0 or res["flags"][i] & pipemodel.F_UNREACHABLE:
            continue
        issued.append(i)
        bc = pipecells.bank_cycles(res, i)
        if bc is None:
            bank_unknown = True             # one unknown row leaves the slice's total unknown, never a partial sum
        else:
            bank_conflicts += bc
        if prev_t is not None:
            dt = max(0, t - prev_t)
            word, setter = pipe_text.why_of(res, i, sass, held)
            bucket = _why_bucket(word)
            own = dt if bucket == "gap" else min(dt, prev_stall)
            wait_by["gap"] += own
            wait_by[bucket] += dt - own
            if bucket != "gap" and dt > own:
                blockers.append({
                    "idx": base + i,
                    "why": word,
                    "reason": bucket,
                    "setter": None if setter is None else base + setter,
                    "delta": dt - own,
                    "op": _op_at(res, sass, i),
                    "setter_op": _op_at(res, sass, setter) if setter is not None else None,
                })
        prev_t = t
        prev_stall = max(int(stall_col[i] if i < len(stall_col) and stall_col[i] is not None else 1), 1)
    if not issued:
        return {"insns": 0, "t_start": None, "t_end": None, "cycles": 0, "ipc": None,
                "stall_cy": 0, "wait_cy": 0, "wait_by_why": wait_by,
                "dominant_wait": None, "bank_conflicts": None, "critical_blockers": []}
    first_i, last_i = issued[0], issued[-1]
    t_start = t_col[first_i] if start is None else start
    tail_st = max(int(stall_col[last_i] if last_i < len(stall_col) else 1), 1)
    t_end = t_col[last_i] + tail_st
    wait_by["gap"] += tail_st
    cycles = max(0, t_end - t_start)
    stall_cy = wait_by["gap"]
    wait_cy = sum(wait_by[k] for k in ("sb", "unit", "bank", "ctl"))
    non_gap = [(wait_by[k], k) for k in ("sb", "unit", "bank", "ctl") if wait_by[k] > 0]
    dom = max(non_gap)[1] if non_gap else "gap"
    blockers.sort(key=lambda b: (-b["delta"], b["idx"]))
    out = {
        "insns": len(issued),
        "t_start": t_start,
        "t_end": t_end,
        "cycles": cycles,
        "ipc": round(len(issued) / cycles, 3) if cycles > 0 else None,
        "stall_cy": stall_cy,
        "wait_cy": wait_cy,
        "wait_by_why": wait_by,
        "dominant_wait": dom,
        "bank_conflicts": None if bank_unknown else bank_conflicts,
        "critical_blockers": blockers[:blockers_limit],
    }
    if isinstance(res.get("mw"), dict):
        mw = res["mw"]
        out["mw"] = {"warps": mw.get("warps"), "span": mw.get("span"), "window": mw.get("window")}
    return out


def loop_body_from_slice(body: dict, rlo: int, rhi: int, loop_iters: int) -> dict:
    """Repeat rows ``[rlo, rhi)`` of ``body`` back-to-back ``loop_iters`` times as one straight block."""
    m = rhi - rlo
    ic_s = body["ic"][rlo:rhi]
    sass_s = body["sass"][rlo:rhi]
    rw_s = body["rw"][rlo:rhi]
    total = m * loop_iters
    return dict(body, ic=ic_s * loop_iters, sass=sass_s * loop_iters, rw=rw_s * loop_iters,
                blocks=[{"id": 0, "first": 0, "last": total - 1, "loop_header": False}],
                edges=[])


def summarize_loop_res(res: dict, sass_rep: Sequence[Optional[str]], slice_len: int,
                       loop_iters: int, *, slice_base: int = 0) -> dict:
    """Summarize per-iteration cycles (cold vs steady) and cross-iteration stalls from ``pipemodel``."""
    held = pipe_text.setters(res, sass_rep, ())
    per_iter = []
    for k in range(loop_iters):
        lo_k, hi_k = k * slice_len, (k + 1) * slice_len
        prev_end = per_iter[-1]["t_end"] if per_iter else None
        s = summarize_slice(res, sass_rep, lo_k, hi_k, held=held, start=prev_end)
        per_iter.append(dict(s, iter=k))
    t_col = res.get("t") or []
    cross_iter = []
    for i in range(slice_len, slice_len * loop_iters):
        t = t_col[i] if i < len(t_col) else -1
        if t is None or t < 0 or res["flags"][i] & pipemodel.F_UNREACHABLE:
            continue
        word, setter = pipe_text.why_of(res, i, sass_rep, held)
        bucket = _why_bucket(word)
        if bucket == "gap" or setter is None:
            continue
        it_c, it_s = i // slice_len, setter // slice_len
        if it_s >= it_c:
            continue
        prev_t = next((t_col[j] for j in range(i - 1, -1, -1) if j < len(t_col) and t_col[j] >= 0), None)
        prev_end = per_iter[it_c - 1]["t_end"]
        dt = t - max(prev_t or 0, prev_end or 0)
        if dt <= 0:
            continue
        cross_iter.append({
            "iter": it_c,
            "idx": slice_base + (i % slice_len),
            "why": word,
            "reason": bucket,
            "setter_iter": it_s,
            "setter_idx": slice_base + (setter % slice_len),
            "delta": dt,
            "op": _op_at(res, sass_rep, i),
            "setter_op": _op_at(res, sass_rep, setter),
        })
    cold = per_iter[0]["cycles"] if per_iter else 0
    steady = per_iter[-1]["cycles"] if per_iter else 0
    return {
        "iters": loop_iters,
        "slice_rows": [slice_base, slice_base + slice_len],
        "cold_cycles": cold,
        "steady_cycles": steady,
        "per_iter": per_iter,
        "cross_iter_waits": sorted(cross_iter, key=lambda x: (-x["delta"], x["iter"], x["idx"]))[:16],
    }


def normalize_perspectives(raw, default_mem: Optional[int] = None) -> Tuple[Optional[List[dict]], Optional[Tuple[int, dict]]]:
    """Validate and normalize ``perspectives`` spec -> list of ``{label, mem_cycles, warps, bank_stall_hides}``.
    A custom perspective without ``mem_cycles`` takes the request's (``default_mem``), else None, the arch's
    default, as the request's own walk does."""
    if raw is True:
        raw = [{"label": f"{level} ({cycles} cy), 1w", "mem_cycles": cycles}
               for level, cycles in DEFAULT_MEM_CYCLES.items()]
        raw.insert(1, dict(raw[0], label=raw[0]["label"] + ", stall-hides", bank_stall_hides=True))
        raw.extend(dict(raw[0], label=f"L1 ({raw[0]['mem_cycles']} cy), {w}w", warps=w) for w in (4, 8))
    if not isinstance(raw, list) or not raw or len(raw) > MAX_CUSTOM_PERSPECTIVES:
        return None, _bad("bad_request", f"'perspectives' must be true or a list of 1..{MAX_CUSTOM_PERSPECTIVES} perspective objects")
    out = []
    for k, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, _bad("bad_request", f"perspectives[{k}] must be an object")
        if set(item) - {"mem_cycles", "label", "warps", "bank_stall_hides"}:
            return None, _bad("bad_request", f"perspectives[{k}] has unknown options")
        if "label" in item and (not isinstance(item["label"], str) or not 1 <= len(item["label"]) <= 128):
            return None, _bad("bad_request", f"perspectives[{k}].label must be 1..128 characters")
        mc = item.get("mem_cycles", default_mem)
        why = pipemodel.mem_cycles_error(mc) if mc is not None else None
        if why:
            return None, _bad("bad_request", f"perspectives[{k}]: {why}")
        w = item.get("warps", 1)
        why = pipemodel.warps_error(w)
        if why:
            return None, _bad("bad_request", f"perspectives[{k}]: {why}")
        h = item.get("bank_stall_hides", False)
        if not isinstance(h, bool):
            return None, _bad("bad_request", f"perspectives[{k}]: bank_stall_hides must be bool")
        lbl = item.get("label") or f"mem={'default' if mc is None else mc}, {w}w" + (", stall-hides" if h else "")
        out.append({"label": str(lbl), "mem_cycles": mc, "warps": w, "bank_stall_hides": h})
    return out, None


def evaluate_perspectives(specs: List[dict], canon: str, eval_fn: Callable[..., Tuple[Optional[dict], Optional[Tuple[int, dict]]]],
                          target_sass: Sequence[Optional[str]], *, rlo: int = 0, rhi: Optional[int] = None,
                          base: int = 0, guard_on: Sequence[int] = (), loop_iters: int = 1,
                          loop_slice_len: Optional[int] = None) -> List[dict]:
    """Evaluate every perspective using the caller's ``eval_fn(mem_cycles=..., warps=..., bank_stall_hides=...)``."""
    rows_out = []
    for p in specs:
        w = p["warps"]
        why_w = pipemodel.mw_arch_error(canon, w) if w > 1 else None
        if why_w:
            rows_out.append({**p, "skipped": why_w})
            continue
        why_work = pipemodel.mw_work_error(w, len(target_sass)) if w > 1 else None
        if why_work:
            rows_out.append({**p, "skipped": why_work})
            continue
        options = dict(warps=w, bank_stall_hides=p["bank_stall_hides"])
        if p["mem_cycles"] is not None:
            options["mem_cycles"] = p["mem_cycles"]
        res, err = eval_fn(**options)
        if err is not None or res is None:
            msg = err[1].get("error") if isinstance(err, tuple) and len(err) == 2 and isinstance(err[1], dict) else "model error"
            rows_out.append({**p, "error": msg})
            continue
        p = dict(p, mem_cycles=res.get("mem_cycles", p["mem_cycles"]))      # the default resolved, as the walk ran
        if loop_iters > 1 and loop_slice_len:
            lp = summarize_loop_res(res, target_sass, loop_slice_len, loop_iters, slice_base=base + rlo)
            entry = {**p, **lp["per_iter"][-1], "cold_cycles": lp["cold_cycles"],
                     "steady_cycles": lp["steady_cycles"], "cross_iter_waits": lp["cross_iter_waits"][:3]}
        else:
            s = summarize_slice(res, target_sass, rlo, rhi, base=base, guard_on=guard_on, blockers_limit=3)
            entry = {**p, **s}
        if isinstance(res.get("mw"), dict):
            mw = res["mw"]
            entry["mw_span"] = mw.get("span")
            entry["mw_window"] = mw.get("window")
        rows_out.append(entry)
    return rows_out


def format_sass_blocks_text(sass_blocks: List[dict], who: str, arch: str, mem_cycles: int, warps: int) -> str:
    """Compact LLM-readable text table for ``blocks: 'sass'``."""
    lines = [
        f"sass_pipe __sass__ blocks ({who} {arch}, mem_cycles={mem_cycles}, warps={warps}): {len(sass_blocks)} blocks",
        "block_lines | insts | rows        | insns | end_cy | stall | wait  | dom_wait | bank | top_blocker",
    ]
    for b in sass_blocks:
        ln = f"{b['open_line']}..{b['close_line']}"
        insts = b["instances"]
        if insts == 0 or not b.get("summary"):
            lines.append(f"{ln:<11} | {insts:>5} | {'-':<11} | {'0':>5} | {'-':>6} | {'-':>5} | {'-':>5} | {'-':<8} | {'-':>4} | unshipped")
            continue
        s = b["summary"]
        r = b["rows"]
        span_s = f"[{r[0]},{r[1]})"
        bank_s = "-" if s["bank_conflicts"] is None else str(s["bank_conflicts"])
        top = s["critical_blockers"][0] if s["critical_blockers"] else None
        top_s = f"[{top['idx']}] {top['why']}({top['setter']}) +{top['delta']}" if top else "-"
        lines.append(
            f"{ln:<11} | {insts:>5} | {span_s:<11} | {s['insns']:>5} | {s['cycles']:>6} | "
            f"{s['stall_cy']:>5} | {s['wait_cy']:>5} | {str(s['dominant_wait'] or '-'):<8} | "
            f"{bank_s:>4} | {top_s}"
        )
        if insts > 1:
            lines.append(f"  instances ({insts}): {', '.join(f'[{a},{z})' for a, z in b['instance_spans'])}")
    return "\n".join(lines)


def format_perspectives_text(persps: List[dict], *, loop_iters: int = 1) -> str:
    """Compact LLM-readable multi-perspective matrix."""
    lines = ["SM Latency Perspectives:"]
    if loop_iters > 1:
        lines.append("perspective                   | cold | steady | mw_span | top_cross_iter_waits")
        for p in persps:
            if "skipped" in p:
                lines.append(f"{p['label']:<29} | skipped: {p['skipped']}")
                continue
            if "error" in p:
                lines.append(f"{p['label']:<29} | error: {p['error']}")
                continue
            mw_s = str(p["mw_span"]) if p.get("mw_span") is not None else "-"
            ci = ", ".join(f"[{w['idx']}]{w['why']}<-it{w['setter_iter']}[{w['setter_idx']}]:+{w['delta']}"
                           for w in (p.get("cross_iter_waits") or [])[:2]) or "-"
            lines.append(f"{p['label']:<29} | {p['cold_cycles']:>4} | {p['steady_cycles']:>6} | {mw_s:>7} | {ci}")
    else:
        lines.append("perspective                   | cy    | ipc   | mw_span | gap  | sb   | unit | bank | ctl  | top_blocker")
        for p in persps:
            if "skipped" in p:
                lines.append(f"{p['label']:<29} | skipped: {p['skipped']}")
                continue
            if "error" in p:
                lines.append(f"{p['label']:<29} | error: {p['error']}")
                continue
            wb = p.get("wait_by_why") or {}
            mw_s = str(p["mw_span"]) if p.get("mw_span") is not None else "-"
            ipc_s = f"{p['ipc']:.2f}" if p.get("ipc") is not None else "-"
            top = (p.get("critical_blockers") or [None])[0]
            top_s = f"[{top['idx']}]{top['why']}+{top['delta']}" if top else "-"
            lines.append(
                f"{p['label']:<29} | {p['cycles']:>5} | {ipc_s:>5} | {mw_s:>7} | "
                f"{wb.get('gap', 0):>4} | {wb.get('sb', 0):>4} | {wb.get('unit', 0):>4} | "
                f"{wb.get('bank', 0):>4} | {wb.get('ctl', 0):>4} | {top_s}"
            )
    return "\n".join(lines)


def format_loop_text(loop_info: dict) -> str:
    """Compact LLM-readable loop back-edge summary."""
    lines = [
        f"Loop Replay ({loop_info['iters']}x over rows [{loop_info['slice_rows'][0]},{loop_info['slice_rows'][1]})): "
        f"cold iter0={loop_info['cold_cycles']} cy, steady iter{loop_info['iters'] - 1}={loop_info['steady_cycles']} cy"
    ]
    for it in loop_info["per_iter"]:
        wb = it["wait_by_why"]
        lines.append(
            f"  iter {it['iter']}: t=[{it['t_start']}..{it['t_end']}) {it['cycles']} cy "
            f"(gap={wb['gap']} sb={wb['sb']} unit={wb['unit']} bank={wb['bank']} ctl={wb['ctl']})"
        )
    if loop_info["cross_iter_waits"]:
        lines.append("  cross-iter stalls:")
        for w in loop_info["cross_iter_waits"]:
            lines.append(
                f"    iter {w['iter']} [{w['idx']}] {w['op']} waited +{w['delta']} cy on "
                f"{w['why']} set by iter {w['setter_iter']} [{w['setter_idx']}] {w['setter_op']}"
            )
    return "\n".join(lines)


def _crit_top_str(blockers: Sequence[dict]) -> str:
    return ";".join(
        f"[{b['idx']}]{b['why']}@{b['setter'] if b.get('setter') is not None else '-'}:+{b['delta']}"
        for b in blockers[:3]
    )


def _metrics(summary):
    waits = summary.get("wait_by_why", {})
    return [summary.get("cycles"), summary.get("ipc"), *(waits.get(k) for k in WHY_BUCKETS)]


def format_sass_blocks_tsv(sass_blocks: List[dict]) -> str:
    lines = [BLOCKS_TSV_HEADER]
    for b in sass_blocks:
        s = b.get("summary") or {}
        lines.append(pipe_text.tsv_row((
            b["open_line"], b["close_line"], b["instances"], *(b["rows"] or ("", "")),
            s.get("insns", 0), *_metrics(s), s.get("dominant_wait"),
            s.get("bank_conflicts"), _crit_top_str(s.get("critical_blockers", ())))))
    return "\n".join(lines) + "\n"


def format_perspectives_tsv(persps: List[dict], *, loop_iters: int = 1) -> str:
    lines = [PERSP_TSV_HEADER]
    for p in persps:
        status = next((k for k in ("skipped", "error") if k in p), "ok")
        crit = _crit_top_str(p.get("critical_blockers", ()))
        if loop_iters > 1:
            crit = ";".join(f"[{w['idx']}]{w['why']}@it{w['setter_iter']}[{w['setter_idx']}]:+{w['delta']}"
                            for w in p.get("cross_iter_waits", ()))
        lines.append(pipe_text.tsv_row((
            p["label"], p["mem_cycles"], p["warps"], int(p["bank_stall_hides"]), loop_iters,
            *_metrics(p), p.get("bank_conflicts"), crit, p.get("cold_cycles"), p.get("mw_span"),
            status, p.get(status))))
    return "\n".join(lines) + "\n"


def _write_table(root: Path, relative: Path, data: bytes) -> str:
    """Anchor creation and atomic replacement to the same directory, without following links."""
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            try:
                os.mkdir(part, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        # a table the next request can write again, so no fsync
        atomic_write_bytes(relative.name, data, mode=0o600, create_mode=0o600, fsync=False, dir_fd=fd)
    finally:
        os.close(fd)
    return str(root / relative)


def tsv_reply(cfg, body, reply, table, summary=None):
    """Apply the same inline limits and path policy to both row and block tables."""
    data = table.encode()
    rows = table.count("\n") - 1
    spill = rows > TSV_INLINE_MAX_ROWS or len(data) > TSV_INLINE_MAX_BYTES
    reply.update(tsv_rows=rows, tsv_bytes=len(data), truncated=spill)
    if summary:
        reply["summary_tsv"] = summary
    if spill:
        reply["tsv_preview"] = "\n".join(table.split("\n", TSV_PREVIEW_ROWS + 1)[:TSV_PREVIEW_ROWS + 1]) + "\n"
    else:
        reply["tsv"] = table
    if spill or body.get("save_tsv") or "tsv_path" in body:
        if not getattr(cfg, "workdir", None) or serve_mode.keep_nothing():
            return _bad("no_workspace", "TSV output needs a writable workspace. Select fewer rows for inline output.")
        try:
            root = Path(cfg.workdir).resolve()
            digest = hashlib.sha256(data + b"\0" + (summary or "").encode()).hexdigest()[:24]
            path = Path(body.get("tsv_path", f".products/sass-pipe/{digest}.tsv"))
            if path.is_absolute():
                if not path.is_relative_to(root):
                    return _bad("bad_request", "'tsv_path' escapes the workspace")
                path = path.relative_to(root)
            if ".." in path.parts or path.suffix != ".tsv" or (root / path).is_symlink():
                return _bad("bad_request", "'tsv_path' escapes the workspace or is not a .tsv file")
            # the summary first: a refused write of it then leaves an earlier table at tsv_path as it was
            if summary:
                reply["summary_tsv_path"] = _write_table(root, path.with_suffix(".summary.tsv"), summary.encode())
            reply["tsv_path"] = _write_table(root, path, data)
        except (OSError, ValueError) as e:
            return _bad("tsv_write_failed", f"cannot write TSV in the workspace: {e}")
    return 200, reply


def row_src_and_blocks(L: Optional[listing_src.Listing], raw_blocks: Sequence[dict],
                       n: int, base: int = 0) -> Tuple[List[Optional[int]], List[Optional[int]]]:
    """Per-row ``src_line`` and ``block_id`` lists of length ``n`` starting at flow idx ``base``."""
    src_out: List[Optional[int]] = [None] * n
    if L is not None:
        for r in L.insns:
            if not isinstance(r, dict) or "label" in r:
                continue
            idx = r.get("idx")
            if isinstance(idx, int) and not isinstance(idx, bool):
                k = idx - base
                if 0 <= k < n:
                    src_out[k] = r.get("src_line")     # a row's own source line or none, never its listing line
    blk_out: List[Optional[int]] = [None] * n
    for b in L.flow["blocks"] if L else raw_blocks:
        if not isinstance(b, dict):
            continue
        bid = b.get("id")
        first, last = b.get("first"), b.get("last")
        if not (isinstance(bid, int) and isinstance(first, int) and isinstance(last, int)):
            continue
        for k in range(max(0, first - base), min(n, last + 1 - base)):
            blk_out[k] = bid
    return src_out, blk_out

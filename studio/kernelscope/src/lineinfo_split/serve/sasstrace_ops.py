"""POST /api/sass_trace: every destination write of every SASS row, for a range
of warps, as a per-warp record stream (docs/SASS_TRACE.md).

The ktime op's sibling: the same launch, args, inputs and gpu_type resolution,
then the sasstrace engine builds the instrumented cubin, runs it beside the base
in one dispatch and returns the ``kernelscope/sasstrace@1`` document. The document
and its zlib-compressed records are the run's capture item (captures.py); ``/api/sass_trace_get``
serves one page of one warp's records for the lanes asked. ``version_id`` traces a saved
state's frozen cubin as ktime times one, and writes nothing of the working copy
(serve/look_measure.py).
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import threading
import time
from typing import List, Optional, Tuple

from .. import captures, kbox_client, mcp_exec, mcp_result, operation_budget as budget_clock, stages
from .. import warp_select
from rsi_core import forksafe, mcp as _mcp
from ..ktime import preboot
from ..ktime import wire as _wire
from ..ktime import runner as _kr_pre
from ..ktime.model import KTIME_ARCHES, KtimeError
from ..sasstrace import addrmap as _addrmap
from ..sasstrace import decode as _decode
from ..sasstrace import driver as _driver
from ..sasstrace import memo as _smemo
from ..sasstrace import page as _page
from ..sasstrace import runner as _runner
from ..sasstrace import slots as _sslots
from ..sasstrace.model import (LANES, PROFILE_AUTO, READS_ADDRESS, RING_MIN_BYTES, SCHEMA, SM_WHO_ENTRY0,
                               WARPS_DEFAULT, WARPS_MAX, Layout, SasstraceError, validate_fence, validate_keep,
                               validate_profile, validate_reads, validate_warps)
from .run import (artifact_version_id, cubin_arch, load_runs,
                  launch_arguments, measured_build, MEASURED_KEYS, new_run_id, persist_run_record,
                  req400, validated_gpu_type, plan_reply_of, launch_plan_reply,
                  plan_args_renamed, resolve_launch)
from .validate import refuse
from .validate import unknown_keys as _unknown_keys
from .validate import (_OpConfig, _ms, _req_name,
                       plan_only_flag, same_value)
from . import long_function, look_measure, plan_versions, smside_ops
from .ktime_ops import engine_arch, stopped_in
from .shard_patches import keep_run_cubins, op_workdir

RUNNER_NAME = "kernelbox-mcp"
RUN_KIND = "sasstrace"
# the document's and the records file's names inside the run's capture item
from ..captures import SASSTRACE_DOC, SASSTRACE_RECORDS  # noqa: E402
_DEFAULT_TIMEOUT_S = 60.0
# crash mode's watchdog (§9): a hang shows in seconds, with room for a traced
# warp several times slower than the kernel
_CRASH_TIMEOUT_S = 10.0
_MAX_TIMEOUT_S = 600.0
CAPTURE_MODES = ("checked", "crash")
# every request key the two ops read; anything else refuses (a GPU verb never guesses)
_SASS_TRACE_KEYS = frozenset({
    "name", "function", "patch_id", "warps", "ring_bytes", "range", "lanes", "format",
    "profile", "capture_mode", "fence", "plan_only", "dry_run", "timeout", "total_timeout",
    "readback_bytes",
    "keep_work", "grid", "block", "shmem", "smem", "cooperative", "args", "input", "dims",
    "gpu_type", "stored_launch", "plan", "shape", "l2_start", "limit", "document",
    "expect_version", "reads", "keep", "sass_blocks", "ranges",
    "address_map",          # §3e: every warp, no records, each buffer's read and written ranges
    "address_log",          # §3f: the memory rows' address registers only, for whole blocks
    "version_id",           # a saved state's frozen build, traced alone (serve/look_measure.py)
    *("dest", "rows", "opcode", "as", "collapse_uniform")})
# Page filters applied before the page is cut. `opcode`, not the CLI's `--op`:
# an {op: ...} sent to the wrong op must refuse, never filter.
_PAGE_FILTER_KEYS = ("dest", "rows", "opcode", "as", "collapse_uniform")
_SASS_TRACE_GET_KEYS = frozenset({
    "run_id", "name", "function", "patch_id", "warp", "lanes", "offset", "limit", "format",
    "document", "list_only", "export", *_PAGE_FILTER_KEYS})
# A stored run's whole-capture exports (sass_trace_get's `export`): an address log's every address, an address
# map's ranges, each as CSV
EXPORTS = ("addresses", "map")
PAGE_DEFAULT = _page.PAGE_DEFAULT
PAGE_MAX = _page.PAGE_MAX
_FORMAT_HELP = ("'format' must be 'columns' (the tab's compact wire form, the default), "
                "'rows' (one object per record with pc, sass, dest and lanes as a "
                "{lane: word} map — the form for a script or an agent), or a text form: "
                "'jsonl', 'table' or 'csv' (the page header as `page`, the records as `text`)")
# Per-instruction tables (tens to hundreds of KB); `document: false` leaves
# them out, since every record page carries its row's pc and sass.
_HEAVY_DOC_KEYS = ("rows", "new_pcs", "pc_map", "sass_identity")


# The most read-back the loss advice asks for: KernelBox's return ceiling
# (remote_cuda MAX_RETURN_BYTES); past it the advice narrows range or warps.
READBACK_ADVICE_MAX = 1 << 30


def lost_record(warps, *, ring_bytes: int, slot_bytes: int, profile: str,
                readback_bytes: Optional[int] = None, keep: str = "newest",
                table_warps: int = 0, rings: Optional[int] = None) -> Optional[dict]:
    """The reply's top-level ``lost``, counted from the decoded warps (``total``
    written, ``lost`` overwritten, ``missing`` in flight), or None when every
    record was kept. ``fix`` names the request keys that avoid the loss: a
    ``ring_bytes`` for the busiest warp (with the ``readback_bytes`` it needs,
    up to READBACK_ADVICE_MAX), else narrowing ``range`` or ``warps``. ``keep``
    "first" keeps all but the ring's last slot, so keeping every record takes one
    slot more (docs/SASS_TRACE.md §2). ``table_warps``: the capture's (model.Layout), since a
    set's header table is part of the buffer the advised read-back must hold. ``rings``: the rings
    the buffer holds when that is more than the warps decoded (a set by SM allocates a ring for every
    chosen SM's warp, and decodes only those a block took)."""
    from ..sasstrace.model import RING_MAX_BYTES, RING_MIN_BYTES
    from ..ktime_lens import pct_of
    lost = sum(int(getattr(w, "lost", 0) or 0) for w in warps)
    in_flight = sum(len(getattr(w, "missing", None) or ()) for w in warps)
    if lost <= 0 and in_flight <= 0:
        return None
    written = sum(int(getattr(w, "total", 0) or 0) for w in warps)
    worst = max(int(getattr(w, "total", 0) or 0) for w in warps)
    wrapped = sum(1 for w in warps if (getattr(w, "lost", 0) or 0) > 0)
    first = keep == "first"
    n = max(rings or len(warps), 1)
    lay = Layout(ring_bytes, n, profile=profile, keep="first" if first else "newest",
                 table_warps=table_warps)
    kept = lay.kept
    out = {"records": lost, "of": written, "pct": pct_of(lost, written) if written else None,
           "warps": wrapped, "kept_per_warp": kept, "keep": "first" if first else "newest",
           # plain words for the page (the maintainer's UI rules): no request keys, which `fix` names
           "why": (f"each warp keeps its first {kept} records and counts the ones after them, so later "
                   "ones were dropped" if first else
                   f"each warp keeps its newest {kept} records, as many as its ring holds, so "
                   "older ones were overwritten")}
    if in_flight:
        out["in_flight"] = in_flight
        out["why"] += (f"; {in_flight} record(s) were in flight when the kernel stopped "
                       "and never landed in a ring")
    if lost <= 0:
        return out
    from .. import abi as _abi
    with _abi.readback_budget(readback_bytes):
        budget = _kr_pre.readback_budget_bytes()
    need = max(RING_MIN_BYTES, 1 << max((worst + (1 if first else 0)) * slot_bytes - 1, 1).bit_length())
    # The budget covers the whole dispatch: the kernel's checked outputs as well as the trace buffer. This capture
    # fit, so its outputs plus its buffer were within its budget; a capture with a ring r fits for certain under
    # that budget plus what the buffer grows by. readback_bytes replaces the budget (abi.readback_budget), so the
    # key carries that whole sum, never the growth alone. A stored capture is read without its request's budget,
    # which held at least its buffer.
    old_buf = lay.buf_bytes
    def readback_for(r: int) -> int:
        return (max(budget, old_buf)
                + Layout(r, n, profile=profile, table_warps=table_warps).buf_bytes - old_buf)
    rb = readback_for(need) if need <= RING_MAX_BYTES else None
    narrow = ("range: [lo, hi) to trace fewer rows, or warps: {first, count} with fewer "
              "warps (a smaller buffer leaves room for a bigger ring)")
    if rb is not None and rb <= READBACK_ADVICE_MAX:
        # the request keys that keep every record, for a client that offers the capture again (the page's button)
        out["keep_all"] = {"ring_bytes": need, "readback_bytes": rb}
        fix = (f"ring_bytes: {need} with readback_bytes: {rb} keeps all {worst} records of the "
               f"busiest warp (the read-back budget of {budget} B grows by what the {n}-warp "
               f"trace buffer grows by); or {narrow}")
    else:
        fit = None
        r = RING_MIN_BYTES
        while r <= RING_MAX_BYTES and readback_for(r) <= READBACK_ADVICE_MAX:
            fit, r = r, r << 1
        fix = (f"narrow range or warps first ({narrow}): a read-back up to "
               f"{READBACK_ADVICE_MAX} B cannot hold every record of {n} warp(s) (the "
               f"busiest wrote {worst})")
        if fit is not None:
            fb = readback_for(fit)
            fix += (f"; the biggest ring that fits is ring_bytes: {fit} "
                    f"({Layout(fit, n, profile=profile, keep=lay.keep).kept} records a warp)"
                    + (f" with readback_bytes: {fb}" if fb > budget else ""))
    out["fix"] = fix
    return out


def _blocks_recorded(blocks: Optional[list], slots, reads: str) -> Optional[list]:
    """§3c: the asked blocks once the plan knows its records. A block none of whose rows writes a record
    (a store records only what it reads, and a branch or barrier nothing) is listed with that reason in
    place of its rows, since the trace holds nothing of it."""
    if not blocks:
        return blocks
    recorded = {s.row for s in slots}
    out = []
    for b in blocks:
        if b.get("rows") and not any(lo <= r < hi for lo, hi in b["rows"] for r in recorded):
            b = {k: v for k, v in b.items() if k != "rows"}
            b["why"] = ("none of its rows writes a record, so the trace holds nothing of it"
                        + (", because a store records only what it reads and this trace records no reads"
                           if reads == "none" else ""))
        out.append(b)
    return out


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _headline(records: int, seen: int, warps: int, rows: int, stopped: bool = False) -> str:
    """The trace's summary line. Warps that ran to the end but recorded nothing get the reason and what to change: on
    a kernel whose warps have roles, a row range can be work that no traced warp does (a megakernel's rows 440-520 on
    block 0's warps 0-7). A crash or hang capture (``stopped``) says its own reason instead, since its warps may have
    stopped before the rows or had their records still in flight."""
    words = f"{_count(records, 'record')} from {seen:,} of {_count(warps, 'warp')}, written by {_count(rows, 'row')}"
    if not records and seen and rows and not stopped:     # no row that records: the selection is the reason
        words += ("; none of these warps ran a row that records, so those rows are other warps' work or did not run "
                  "in this launch: trace other warps or another block, or record other rows")
    return words


def _cut_clause(subject: dict) -> str:
    """What the read-back budget cut (runner.fit_capture's words), as the headline's last sentence. The reply's
    ``readback_cut`` rides beside the document, which the trace view never showed, so a press asking for 16 MiB
    of records per warp got 8 MiB without a word on the page."""
    words = (subject.get("readback_cut") or {}).get("words")
    return f". {words}" if words else ""


def _lost_words(lost: int, layout: Layout, stopped: bool) -> str:
    """The headline's clause for records a ring did not keep (docs/SASS_TRACE.md §2), in plain words with
    no setting names: the page offers a button that keeps them all."""
    if layout.keep == "first":
        return (f"; {_count(lost, 'later record')} not kept, because each warp keeps only its first "
                f"{layout.kept:,}")
    return (f"; {_count(lost, 'earlier record')} overwritten, because each warp keeps only its newest "
            f"{layout.slots:,}" if stopped else
            f"; {_count(lost, 'record')} overwritten, because each warp keeps only its newest "
            f"{layout.slots:,}")


def _lost_of(decoded, doc: dict, readback_bytes: Optional[int] = None) -> dict:
    """``{"lost": ...}`` for a reply over ``decoded``, or {}."""
    try:
        layout = Layout.of_document(doc)
    except (KeyError, TypeError, ValueError):
        return {}
    got = lost_record(decoded.warps, ring_bytes=layout.ring_bytes,
                      slot_bytes=layout.slot_bytes, profile=layout.profile,
                      readback_bytes=readback_bytes, keep=layout.keep,
                      table_warps=layout.table_warps + (SM_WHO_ENTRY0 if layout.sm_table else 0),
                      rings=layout.n_warps)
    return {"lost": got} if got else {}


def _slim_document(doc: dict) -> dict:
    """The document without ``_HEAVY_DOC_KEYS``, naming what was left out."""
    out = {k: v for k, v in doc.items() if k not in _HEAVY_DOC_KEYS}
    left = [k for k in _HEAVY_DOC_KEYS if k in doc]
    if left:
        out["omitted"] = {"keys": left, "rows": len(doc.get("rows") or []),
                          "how": "document: true sends the whole document"}
    return out


def _page_options(body: dict) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """The page keys -> ``({format, keep, as_, collapse}, None)`` or ``(None,
    refusal)``, validated before any work by asking the encoder on an empty page,
    so a bad filter never costs a GPU run."""
    fmt = body.get("format", "columns")
    if fmt not in _page.FORMATS:
        return None, req400(_FORMAT_HELP)

    def _text_list(key):
        v = body.get(key)
        if v is None:
            return None
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            return ",".join(v)
        if isinstance(v, str):
            return v
        raise ValueError(f"'{key}' must be a string or a list of strings")
    try:
        dests = _page.parse_dests(_text_list("dest"))
        ops = _page.parse_ops(_text_list("opcode"))
        rows = body.get("rows")
        if isinstance(rows, list):
            if (len(rows) != 2 or any(v is not None and (isinstance(v, bool)
                                                         or not isinstance(v, int))
                                      for v in rows)):
                raise ValueError("'rows' must be [lo, hi] (row indices, hi exclusive; "
                                 "null for an open end) or \"lo:hi\" (0x for pcs)")
            rows = ":".join("" if v is None else str(v) for v in rows)
        elif rows is not None and not isinstance(rows, str):
            raise ValueError("'rows' must be [lo, hi] or \"lo:hi\"")
        rows = _page.parse_rows(rows)
    except ValueError as e:
        return None, req400(str(e).replace("--rows", "'rows'"), "bad_filter")
    as_ = body.get("as")
    if as_ is not None and as_ not in _page.AS_FORMATS:
        return None, req400(f"'as' must be one of {list(_page.AS_FORMATS)}", "bad_filter")
    collapse = body.get("collapse_uniform", False)
    if not isinstance(collapse, bool):
        return None, req400("'collapse_uniform' must be true or false")
    try:
        _page.encode({"warp": None, "seen": False, "lanes": [], "offset": 0, "limit": 0,
                      "count": 0, "total": 0, "written": 0, "lost": 0, "notes": [],
                      "records": []}, fmt, None, as_, collapse)
    except ValueError as e:
        return None, req400(str(e), "bad_filter")
    return {"format": fmt, "keep": (dests, rows, ops), "as_": as_,
            "collapse": collapse}, None


def _ring_reply(layout: Layout) -> dict:
    """The reply's ring fields once the plan or build chose the ring (docs/SASS_TRACE.md §2):
    ``ring_bytes`` and ``buffer_bytes``, what the run allocates and reads back. Why the ring is that size
    is said once, in the plan's ``ring`` (``why``, ``note``) and the document's ``ring``."""
    return {"ring_bytes": layout.ring_bytes, "buffer_bytes": layout.buf_bytes}


def _stop_fields(exc, phase, t0: float, body: dict) -> dict:
    """A deadline stop's ``error`` in SASS Trace's own words, with the phase that was running
    (``phase``, read before it closes) and the seconds since ``t0``; {} for any other
    failure. BudgetExpired's own words name ktime's budget."""
    if not isinstance(exc, budget_clock.BudgetExpired):
        return {}
    asked = body.get("total_timeout")
    budget = (f"its total_timeout of {asked:g} s"
              if isinstance(asked, (int, float)) and not isinstance(asked, bool) else "its time budget")
    error, where = stopped_in(exc, phase, (
        f"SASS Trace stopped after {time.monotonic() - t0:.0f} s because {budget} ran out; no "
        "further build or GPU work was started"))
    if where.get("phase", {}).get("stage") == "planning":
        error += (" A plan reads the whole function, whatever rows it records, so a long function "
                  "needs a longer total_timeout.")
    return {"error": error, **where}


def _refusal(subject: dict, stage: str, e, t0: float, **extra) -> Tuple[int, dict]:
    return 200, {**subject, "ok": False, "stage": stage, "code": getattr(e, "code", None),
                 "error": str(e), "detail": getattr(e, "detail", {}) or {},
                 "elapsed_ms": _ms(t0), **extra}


# ``ranges``: several [lo, hi) row ranges at once, the rows recorded being those inside any of them.
MAX_RANGES = 64


def _ranges_of(raw) -> Tuple[Optional[List[Tuple[int, int]]], Optional[str]]:
    """``ranges`` -> (its ranges sorted, with overlapping or touching ones merged, None), (None, None) when
    absent, or (None, why)."""
    if raw is None:
        return None, None
    pair = lambda r: (isinstance(r, (list, tuple)) and len(r) == 2
                      and all(isinstance(v, int) and not isinstance(v, bool) for v in r) and 0 <= r[0] < r[1])
    if not (isinstance(raw, list) and 0 < len(raw) <= MAX_RANGES and all(pair(r) for r in raw)):
        return None, (f"'ranges' must be a list of 1 to {MAX_RANGES} [lo, hi] pairs with 0 <= lo < hi "
                      "(hi exclusive): the original rows to record")
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted((int(lo), int(hi)) for lo, hi in raw):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged, None


def _spans_within(a, b) -> List[Tuple[int, int]]:
    """The rows two lists of [lo, hi) spans share, as spans."""
    return sorted((max(x[0], y[0]), min(x[1], y[1])) for x in a for y in b if max(x[0], y[0]) < min(x[1], y[1]))


def _long_function_refusal(cubin: bytes, symbol: str, rows_range, row_spans) -> Optional[Tuple[int, dict]]:
    """A long function's SASS trace records a section of it: ``range``, or the row spans (``ranges``, the
    ``sass_blocks`` rows, or the rows both share), the smaller when both are given (serve/long_function.py).
    Neither cuts the instrumented copy, which carries every reachable row (docs/SASS_TRACE.md §3), so both
    count alike."""
    rows, most = long_function.function_rows(cubin, symbol), long_function.LONG_FUNCTION_ROWS
    if rows is None or rows <= most:
        return None
    hint = (f"send range [lo, hi] (hi exclusive) or ranges of at most {most:,} rows in all, or sass_blocks for "
            "the __sass__ blocks' rows")
    counts = []
    if rows_range is not None:
        counts.append(min(rows_range[1], rows) - rows_range[0])
    if row_spans is not None:
        # only the function's own rows count, as with range above: a range in ranges may run past its end
        counts.append(sum(max(0, min(hi, rows) - lo) for lo, hi in row_spans))
    if not counts:
        return long_function.needs_section(rows, "this function", "the SASS trace", hint)
    reached = min(counts)
    return None if reached <= most else long_function.needs_section(reached, "this selection",
                                                                     "the SASS trace", hint)


def _kernel_stopped(e, capture_mode: str) -> dict:
    """``{"kernel_stopped": "fault" | "hang"}`` when a checked capture failed because a launch of the kernel
    faulted or hung, so no record was read; crash mode reads them anyway (§9), and the page offers it. Else {}.
    A launch counts only on the worker's own words for a device exception or its watchdog
    (mcp_result.kernel_failed), never on an infrastructure failure or a refusal before the launch. A watchdog
    counts only when the worker says it fired in the kernel's RUN request (its worker_request)."""
    if capture_mode != "checked" or getattr(e, "code", None) != "sasstrace_run_failed":
        return {}
    d = getattr(e, "detail", None) or {}
    why = d.get("worker_error")
    res = {"ok": False, "error": why, "error_type": d.get("error_type"),
           "worker_request": d.get("worker_request")}
    if d.get("error_code") or not why or not mcp_result.kernel_failed(res):
        return {}
    low = str(why).lower()
    hung = (mcp_result.run_timed_out(res) or "timed out" in low or "launch_timeout" in low
            or "launchtimeout" in low)
    return {"kernel_stopped": "hang" if hung else "fault"}


def _defaulted_args_note(e, launch_from) -> Optional[str]:
    """The likelier cause of the numeric gate's refusal under default args, or
    None. Default buffers are small, and a kernel reading past them reads the
    trace buffer in the traced run and other memory in the base run."""
    code, text = getattr(e, "code", None), str(e)
    # the gate's words, or its sharper reading when an output holds the trace's tag words
    numeric = (code == "sasstrace_run_failed"
               and text.startswith(("instrumented output differs",
                                    "the traced run's outputs hold the "
                                    "trace's own tag words")))
    # a write past default buffers into the trace header reads as another request's
    overrun = (code == "sasstrace_decode"
               and "buffer header is not the request's" in text
               and "not the one this request placed" not in text)
    launch_from = launch_from or {}
    if not (numeric or overrun) or launch_from.get("args") != "default":
        return None
    # a plan can set the grid and block and leave the args to the default
    others = {v for k, v in launch_from.items() if k != "args"}
    if "plan" in others:
        why, fix = "its plan sets none", "add them to the plan, by name"
    elif "launch_spec" in others:
        why, fix = ("the stored launch carries none",
                    "a plan, or a stored launch from /api/sassrun that has them")
    else:
        why, fix = ("no plan and no stored launch",
                    "a plan, or a stored launch from /api/sassrun")
    return (f"This launch's args are the defaults ({why}), so its buffers are the "
            f"default size. A kernel that reads or writes past them touches the "
            f"trace buffer in the traced run and other memory in the base run, "
            f"without the instrumentation being at fault. Trace it with its real "
            f"args ({fix}) before reading this as a trace bug")


def _guard_region(cfg, name: str, src_path: str,
                  symbol: str) -> Tuple[str, str]:
    """``(kernel, region)``: the source kernel ``symbol`` launches and its text,
    for the launch guards. The main file answers when it holds the body;
    otherwise libclang names the kernel and every defining file, as /api/trace
    reads them (llm.c defines its kernels in llmc/*.cuh). ``region`` is "" when
    neither can tell."""
    from .run import (TemplateDefs, kernel_definition, kernel_region, kernel_region_parts,
                      pick_trace_kernel, read_source_text, build_unit)
    from .sanitize_ops import _demangled_head
    kernel = _demangled_head(symbol)
    # the definition as the build preprocessed it: a define's rename and an #if resolved
    unit = build_unit(cfg, name, src_path)
    text = kernel_definition(src_path, kernel, unit)
    if text:
        return kernel, text
    src = read_source_text(src_path)
    parts = kernel_region_parts(src, kernel) if src is not None else []
    region = "\n".join(text for text, _body in parts)
    # a definition, not a prototype: a prototype's default argument can hold a brace
    if any(body for _text, body in parts):
        return kernel, region
    from .buildmemo import discovery_kw
    disc = discovery_kw(cfg.workdir, cfg.data_dir, name, src_path)
    try:
        from ..gdb_validate import list_kernel_defs
        kdefs = list_kernel_defs(src_path, **disc)
    except Exception:
        return kernel, region
    tdefs = TemplateDefs(src_path, **disc)
    picked, refusal = pick_trace_kernel(
        symbol, list(dict.fromkeys(n for n, _ in kdefs)), tdefs)
    if refusal is not None:
        return kernel, region
    files = sorted({os.path.realpath(f)
                    for n, f in list(kdefs) + list(tdefs.read or ())
                    if n == picked and f})
    return picked, "\n".join(
        r for r in [region] + [kernel_definition(f, picked, unit) or kernel_region(f, picked)
                               for f in files] if r)


def _launch_would_fault(cfg, name: str, symbol: str, shmem, block,
                        block_defaulted: bool) -> Optional[Tuple[str, str, str]]:
    """Why the base run would fault before anything is traced, as ``(message,
    code, hint)``, or None: the CUDA trace's launch guards (serve/run.py) on the
    kernel's defining file. ``extern __shared__`` with no dynamic bytes faults on
    the first shared write; a 2-D ``__shared__`` tile under the 1-D default block
    leaves the tile. An explicit, planned or remembered block is never doubted."""
    needs_2d = block_defaulted and block[1] == 1 == block[2]
    if shmem and not needs_2d:
        return None
    from .patches import _find_source
    from .run import declares_extern_shared, region_needs_2d_block
    src_path = _find_source(cfg, name)
    if not src_path:
        return None
    kernel, region = _guard_region(cfg, name, src_path, symbol)
    if not shmem and declares_extern_shared(region):
        return (f"kernel {kernel!r} declares 'extern __shared__' (dynamic shared "
                f"memory) but this launch carries smem=0, so its base run would "
                f"fault on the first shared write before anything is traced. Send "
                f"the bytes this launch's dims need",
                "dynamic_smem_unset",
                "the launch tab's plan file (smem = <bytes>), or 'shmem' on the "
                "request")
    if needs_2d and region_needs_2d_block(region):
        return (f"kernel {kernel!r} indexes a 2-D __shared__ tile with "
                f"threadIdx.y/.z but no 'block' was given: the trace would launch "
                f"the 1-D default {list(block)}, under which that indexing leaves "
                f"the tile, so the base run faults or writes past its buffers",
                "block_2d_default",
                "send 'block' (e.g. [16, 16, 1]) with any 'grid'/'args'/'dims' "
                "this kernel needs, or run it once through /api/sassrun with a "
                "working launch: that launch is remembered per kernel and "
                "inherited here")
    return None


def parse_warps(w) -> Tuple[Optional[dict], Optional[str]]:
    """``warps`` -> ``({"first", "count"} | {"cta", "warp", "count"} | {"default"}, None)``
    or ``(None, why)``: a global warp range, warps of one block (resolved by
    :func:`warps_of_cta`), or absent: every warp of block 0, up to WARPS_DEFAULT
    (:func:`default_warps`, once the block is known)."""
    if w is None:
        return {"default": True}, None
    if isinstance(w, str) or (isinstance(w, dict) and any(k in w for k in ("blocks", "smids", "in_block"))):
        # a set of warps, in the CUDA trace's words (warp_select.py)
        try:
            return {"set": warp_select.parse(w)}, None
        except warp_select.WarpSelectError as e:
            return None, str(e)
    if not isinstance(w, dict):
        return None, ("'warps' must be an object: {first, count}, {cta, warp, count}, or a set "
                      f"{warp_select.EXAMPLE}")
    if "cta" not in w and "warp" not in w:
        if set(w) - {"first", "count"}:
            return None, (f"'warps' takes first and count (a range of global warp "
                          f"indices) or cta, warp and count (warps of one block), not "
                          f"{sorted(set(w) - {'first', 'count'})}")
        return {"first": w.get("first"), "count": w.get("count")}, None
    extra = set(w) - {"cta", "warp", "count"}
    if extra:
        return None, (f"'warps' with cta takes cta, warp and count, not {sorted(extra)} "
                      f"(give first/count OR cta/warp)")
    cta = w.get("cta", 0)
    if isinstance(cta, int) and not isinstance(cta, bool):
        cta = [cta] if cta >= 0 else None
    if (not isinstance(cta, list) or not 1 <= len(cta) <= 3
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in cta)):
        return None, ("'warps.cta' must be a block: its linear index, or [x], [x, y] "
                      "or [x, y, z], non-negative ints")
    warp = w.get("warp", 0)
    if warp != "all" and (isinstance(warp, bool) or not isinstance(warp, int) or warp < 0):
        return None, "'warps.warp' must be a warp index in the block (0, 1, ...) or \"all\""
    count = w.get("count")
    if count is not None and (warp == "all" or isinstance(count, bool)
                              or not isinstance(count, int) or count < 1):
        return None, ("'warps.count' is a positive int: how many warps from 'warp' "
                      "(not with \"all\")")
    return {"cta": list(cta), "warp": warp, "count": count}, None


def _warps_reply(first_warp: int, n_warps: int, warp_ids, named: Optional[dict]) -> dict:
    """What a reply and a stored trace say of the traced warps: the range, and for a set its ids
    in ring order (``ids``, only when they are not one run) and the words that named it
    (``named``: the checked set's ``describe()``)."""
    out = {"first": first_warp, "count": n_warps}
    if warp_ids:
        out["ids"] = list(warp_ids)
    if named is not None:
        # blocks and in_block, or for a set by SM smids, in_block and one_block_per_sm
        out.update({k: v for k, v in named.items() if k not in ("count", "blocks_per_sm")})
    return out


def _idle_sm_warning(outcome) -> List[str]:
    """One warning naming the chosen SMs that ran no block of the launch, or none: their rings are
    empty, which the headline's counts of warps do not show."""
    sms = getattr(outcome, "sms", None) or []
    idle = [s["smid"] for s in sms if not s["blocks"]]
    if not idle:
        return []
    return [f"{len(idle)} of the {len(sms)} chosen SMs ran no block of this launch (SMs "
            f"{', '.join(str(s) for s in idle[:16])}{', ...' if len(idle) > 16 else ''}), so their rings "
            "are empty: warps.ids holds null for them"]


def _set_keys(warps) -> set:
    """The keys a request's ``warps`` gives a value, in its object or its text form."""
    if isinstance(warps, str):
        return {token.partition("=")[0] for token in warps.split()}
    return {k for k, v in warps.items() if v is not None} if isinstance(warps, dict) else set()


def traced_words(traced: List[int]) -> str:
    """The traced warps in words: a range as its ends, a set as its warps (a set by SM's come in
    ring order, with None for a ring no block took)."""
    traced = sorted(w for w in traced if w is not None)
    if not traced:
        return "no warp"
    if traced[-1] - traced[0] + 1 == len(traced):
        return f"warps {traced[0]}..{traced[-1]}"
    shown = ", ".join(str(w) for w in traced[:16])
    return f"warps {shown}" + (f" and {len(traced) - 16} more" if len(traced) > 16 else "")


def default_warps(block, *, all_words: str = 'warps {"cta": 0, "warp": "all"}'
                  ) -> Tuple[Tuple[int, int], Optional[str]]:
    """The warps a request that names none traces (docs/SASS_TRACE.md §9): every warp of
    block 0, up to WARPS_DEFAULT -> ``((first, count), note)``; the note says when the
    block holds more than that, and ``all_words`` is how the caller asks for all of them."""
    b = (list(block) + [1, 1, 1])[:3]
    wpb = max(1, (b[0] * b[1] * b[2] + 31) // 32)
    n = min(WARPS_DEFAULT, wpb)
    note = (f"the default traces the first {n} of block 0's {wpb} warps; {all_words} "
            "traces them all" if wpb > n else None)
    return (0, n), note


def log_warps(grid, block, readback_bytes: int, ring_bytes: Optional[int]):
    """The warps an address log that names none records (§3f): every warp of as many whole blocks from block 0
    as WARPS_MAX and the read-back budget hold -> ``(n_warps, ring_bytes, note)``. A block the budget cannot
    hold whole is cut, and the note says so."""
    b = (list(block) + [1, 1, 1])[:3]
    wpb = max(1, (b[0] * b[1] * b[2] + 31) // 32)
    total = _runner.warps_of_launch({"grid": list(grid), "block": list(block)})
    want = min(total, WARPS_MAX // wpb * wpb or WARPS_MAX)
    ring, n, cut = _runner.fit_capture(ring_bytes, want, readback_bytes)
    whole = n // wpb * wpb
    if whole:
        # the blocks are named only when warps were cut, and a cut of the asked ring is said in its own words
        # (a ring cut alone read as "holds N whole block(s)", which blamed warps that were all traced)
        warps_cut = whole < want
        n = whole
        ring, n, again = _runner.fit_capture(ring_bytes, n, readback_bytes)
        said = ([f"The read-back budget holds {n // wpb} whole block(s) of {wpb} warps."] if warps_cut else []) \
            + ([again] if again else [])
        return n, ring, " ".join(said) or None
    return n, ring, f"the read-back budget holds {n} of block 0's {wpb} warps: {cut}"


def warps_of_cta(sel: dict, grid, block) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """``{cta, warp, count}`` -> the global ``(first, count)``: ``linear_cta *
    warps_per_block + warp`` (ktime/epilogue.py ``_warp_index_rows``)."""
    gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
    wpb = (block[0] * block[1] * block[2] + 31) // 32
    cta = sel["cta"]
    if len(cta) == 1:
        lin = cta[0]
        if lin >= gx * gy * gz:
            return None, f"block {lin} is outside the grid of {gx * gy * gz} block(s)"
    else:
        x, y, z = (cta + [0, 0])[:3]
        if x >= gx or y >= gy or z >= gz:
            return None, f"block {cta} is outside the grid {[gx, gy, gz]}"
        lin = x + y * gx + z * gx * gy
    if sel["warp"] == "all":
        return (lin * wpb, wpb), None
    warp, count = sel["warp"], sel["count"] or 1
    if warp + count > wpb:
        return None, (f"warps {warp}..{warp + count - 1} of the block: a {list(block)} "
                      f"block has {wpb} warp(s)")
    return (lin * wpb + warp, count), None


def _op_sass_trace(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Every destination write of every SASS row of a warp range, recorded on the GPU into per-warp rings (kernelscope/sasstrace@1; docs/SASS_TRACE.md)."""
    t_op = time.monotonic()
    try:
        deadline = budget_clock.after(body.get("total_timeout"))
    except ValueError as exc:
        return req400(str(exc))
    publication: dict = {}
    try:
        with budget_clock.scope(deadline):
            code, payload = _sass_trace_impl(cfg, body, publication)
    except budget_clock.ToolFailure as exc:
        code, payload = 200, {"ok": False, "stage": "sass_trace", "code": exc.code,
                             "error": str(exc),
                             **_stop_fields(exc, stages.current_phase(), t_op, body),
                             "name": body.get("name"),
                             "function": body.get("function"), **publication}
    if isinstance(payload, dict) and "elapsed_ms" in payload:
        payload["elapsed_ms"] = _ms(t_op)
    return code, payload


# an argument's keys that say how its result is read back or checked, not what the kernel computes (recording_key)
_NOT_RECORDING = ("read_back", "tol", "rtol", "atol", "expected", "check", "role")


def _fit_ring(body: dict, sel: dict, grid, block, n_warps: int, readback_bytes: int, warp_ids, sm_set):
    """The ring and the warps sized to the read-back budget before any plan or build: a ring or warps past
    it are cut, and ring_cut says so. -> ``((ring_bytes, n_warps, ring_cut, ring_auto, table_warps), None)``
    or ``(None, refusal)``."""
    try:
        asked_warps = n_warps
        # a set's header holds an entry a grid warp, which the fit and the inline ring count
        table_warps = _driver.table_warps_of(grid, block) if warp_ids or sm_set else 0
        if sm_set:
            # a set by SM's header holds its tables too (model.Layout.sm_header)
            table_warps += SM_WHO_ENTRY0
        ring_bytes, n_warps, ring_cut = _runner.fit_capture(body.get("ring_bytes"), n_warps,
                                                            readback_bytes, table_warps)
        if "set" in sel and n_warps < asked_warps:
            # a range is cut from its end and says so; a set names each warp, so it refuses
            return None, req400(f"the set names {asked_warps} warps, and the read-back budget holds "
                                f"{n_warps} at the smallest ring: name fewer blocks or fewer warps in each",
                                "sasstrace_no_budget")
        # §2: with no ring_bytes, ring_bytes is the cap, and the plan sizes the ring from the program
        ring_auto = body.get("ring_bytes") is None
    except SasstraceError as e:
        # a malformed value is bad_request; an unreadable buffer keeps its code
        return None, req400(str(e), e.code if e.code == "sasstrace_no_budget" else "bad_request")
    return (ring_bytes, n_warps, ring_cut, ring_auto, table_warps), None

def _sass_trace_impl(cfg: _OpConfig, body: dict, publication: dict) -> Tuple[int, dict]:
    t_op = time.monotonic()
    err = _unknown_keys(body, _SASS_TRACE_KEYS, "sass_trace")
    if err is not None:
        return err
    plan_only, perr = plan_only_flag(body)
    if perr is not None:
        return perr
    if not isinstance(body.get("keep_work", False), bool):
        return req400("'keep_work' must be true or false")
    # 'smem' is /api/trace's spelling of 'shmem'; a contradiction refuses
    if "smem" in body:
        if "shmem" in body and not same_value(body["shmem"], body["smem"]):
            return req400("'smem' and 'shmem' both given and differ "
                           f"({body['smem']!r} vs {body['shmem']!r}) — send one")
        body = dict(body)
        body["shmem"] = body.pop("smem")
    readback_bytes = body.get("readback_bytes")
    if readback_bytes is not None and (isinstance(readback_bytes, bool)
                                       or not isinstance(readback_bytes, int) or readback_bytes < 1):
        return req400("'readback_bytes' must be a positive int (this request's result-leg "
                       "budget for the trace buffer) or absent")
    readback_asked = readback_bytes
    if readback_bytes is None:
        # docs/SASS_TRACE.md §2: a budget large enough that a hand-written kernel's run
        # keeps its records, where KernelBox returns through a volume
        readback_bytes = _runner.default_readback_bytes()
    stages.progress("resolving", "launch, args and inputs")
    capture_mode = body.get("capture_mode", "checked")
    if capture_mode not in CAPTURE_MODES:
        return req400(f"'capture_mode' must be one of {', '.join(CAPTURE_MODES)}: "
                       f"checked (base runs and the numeric gate) or crash (one traced "
                       f"launch, read even if the kernel faults or hangs)")
    try:
        profile = validate_profile(body.get("profile"))
        fence = validate_fence(body.get("fence"))
        reads = validate_reads(body.get("reads"))
        keep = validate_keep(body.get("keep"), capture_mode)
        sel, why = parse_warps(body.get("warps"))
        if why is not None:
            return req400(why, "bad_warps")
        if "first" in sel:
            first_warp, n_warps = validate_warps(sel["first"], sel["count"])
    except SasstraceError as e:
        return req400(str(e), "bad_request")
    # §3e: an address map runs every warp of the grid and records no row, so what picks warps, rows or a ring
    # has nothing to pick, and refuses rather than being dropped
    address_map = body.get("address_map", False)
    if not isinstance(address_map, bool):
        return req400("'address_map' must be true or false")
    if address_map:
        clash = [k for k in ("warps", "range", "ranges", "sass_blocks", "ring_bytes", "keep", "reads", "profile")
                 if body.get(k) is not None] + (["capture_mode crash"] if capture_mode == "crash" else [])
        if clash:
            return req400(f"an address map runs every warp and records no row, so it takes no "
                          f"{', '.join(clash)}: send address_map alone", "bad_request")
    # §3f: the address log records the memory rows' address registers only, so it takes no reads
    address_log = body.get("address_log", False)
    if not isinstance(address_log, bool):
        return req400("'address_log' must be true or false")
    if address_log and (address_map or body.get("reads") is not None):
        return req400("the address log records only the memory rows' address registers, so it takes no "
                      "reads and no address_map", "bad_request")
    if address_log:
        reads = READS_ADDRESS                   # what its records hold, on the reply and in both keys
    rng = body.get("range")
    rows_range = None
    if rng is not None:
        if (not isinstance(rng, (list, tuple)) or len(rng) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in rng)):
            return req400("'range' must be [lo, hi]: the original rows to record", "bad_range")
        rows_range = (int(rng[0]), int(rng[1]))
    # several ranges: they reach the engine as row spans, as the __sass__ blocks' rows do, so they change only
    # which rows are recorded
    ranges, why = _ranges_of(body.get("ranges"))
    if why is not None:
        return req400(why, "bad_range")
    if ranges is not None and rows_range is not None:
        return req400("send 'range' or 'ranges', not both", "bad_range")
    # §3c: the rows of the __sass__ blocks only, resolved once the traced cubin is known
    from . import sasstrace_blocks as _sblocks
    blocks_ask, why = _sblocks.validate(body.get("sass_blocks"))
    if why is not None:
        return req400(why, "bad_sass_blocks")
    # the lanes the first page carries (§7); the capture records all 32
    lanes = body.get("lanes")
    if lanes is not None:
        if (not isinstance(lanes, list)
                or any(isinstance(l, bool) or not isinstance(l, int) or not 0 <= l < LANES
                       for l in lanes)):
            return req400(f"'lanes' must be a list of lane indices 0..{LANES - 1}", "bad_lanes")
    page_opts, perr = _page_options(body)
    if perr is not None:
        return perr
    first_limit = body.get("limit", PAGE_DEFAULT)
    if (isinstance(first_limit, bool) or not isinstance(first_limit, int)
            or not 0 <= first_limit <= PAGE_MAX):
        return req400(f"'limit' must be an int 0..{PAGE_MAX} (records on the first page)")
    want_doc = body.get("document", True)
    if not isinstance(want_doc, bool):
        return req400("'document' must be true (the whole document) or false (without "
                       "its per-instruction tables)")
    l2_asked, l2_why = l2_start_refusal(body.get("l2_start"), capture_mode)
    if l2_why is not None:
        return req400(l2_why, "bad_request")
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    # `version_id` traces a saved state's frozen cubin; the working copy stays as is
    look, refusal = look_measure.resolve(cfg, name, body)
    if refusal is not None:
        return refusal
    if look is not None and blocks_ask is not None:
        # a block's rows are proven from the working copy's artifact and its inline SASS apply's
        # bind report (sasstrace_blocks.resolve), which are not a saved state's
        return req400("'sass_blocks' finds a block's rows through the working copy's artifact and "
                      "its inline SASS apply, which are not a saved state's: omit it to trace the "
                      "state's rows, or " + look_measure.INSTEAD, "look_measure_conflict")
    # the base, the patch history, the patch the marker-twin gate passed (`judged`: run.gate_base)
    # and the bytes' path, as ktime acquires them
    from .run import acquire_capture_subject
    held, refusal = acquire_capture_subject(cfg, name, body, verb="sass_trace", look=look)
    if refusal is not None:
        return refusal
    base, pj, pid, judged, cubin_path = (held.base, held.patches, held.patch_id, held.judged,
                                         held.path)
    arch = engine_arch(cubin_arch(cubin_path))
    if arch is None:
        return 200, {"ok": False, "stage": "sass_trace", "code": "sasstrace_arch",
                     "name": name,
                     "error": f"SASS trace instruments the fleet's arches only "
                              f"({', '.join(KTIME_ARCHES)}); this cubin is "
                              f"{cubin_arch(cubin_path) or 'unreadable'}"}
    use_stored = body.get("stored_launch", True)
    if not isinstance(use_stored, bool):
        return req400("'stored_launch' must be a boolean or absent")
    with stages.span("resolve_launch"):
        # a trace from look evaluates no plan (its evaluation files are the working copy's)
        res, refusal = resolve_launch(cfg, name, body, verb="sass_trace",
                                      use_stored=use_stored, evaluate_plan=look is None)
    if refusal is not None:
        return refusal
    if look is not None:
        refusal = look_measure.plan_refusal(res, name, body.get("function"))
        if refusal is not None:
            return refusal
    body, stored_used, launch_from = res.body, res.stored_used, res.launch_from
    with stages.span("gpu_type"):
        gpu_type, gt_err = validated_gpu_type(body, cfg, cubin_path=cubin_path)
    if gt_err is not None:
        return gt_err
    if not look_measure.earlier(cfg, name, look) and not plan_only:  # a plan_only uses no GPU, and an earlier version is not this plan's
        from .run.gpu import gpu_arch_lock_refusal
        lock = gpu_arch_lock_refusal(gpu_type, (res.plan or {}).get("allowed_arches"))
        if lock is not None:
            return lock
    from .staleness import refusal as freshness_refusal
    stale = freshness_refusal(cfg, "sass_trace", dict(body, name=name, gpu_type=gpu_type))
    if stale is not None:
        return stale
    # the launch ktime and profile check too: an unset grid or block (or kernel_new's made-up
    # plan sizes) runs, and the reply says so first
    from .capture_launch import launch_dims
    from .validate import Refusal
    try:
        grid, block, shmem = launch_dims(name, body, res, gpu_type, cfg=cfg)
    except Refusal as r:
        return r.reply
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return req400("missing 'function' (the kernel symbol to trace)")
    cooperative = body.get("cooperative", False) or False
    if not isinstance(cooperative, bool):
        return req400("'cooperative' must be a boolean or absent")
    timeout_s = body.get("timeout", _CRASH_TIMEOUT_S if capture_mode == "crash"
                         else _DEFAULT_TIMEOUT_S)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not 1.0 <= float(timeout_s) <= _MAX_TIMEOUT_S:
        return req400(f"'timeout' must be a number 1..{_MAX_TIMEOUT_S:g} (seconds "
                       "for the ONE dispatch of base + traced run)")
    default_note = None
    # no warps: block 0's first warps, but whole blocks for an address log and every warp for a map
    whole_blocks = bool(sel.get("default")) and address_log
    if sel.get("default") and not (address_map or address_log):
        (first_warp, n_warps), default_note = default_warps(block)
    warp_ids = named = sm_set = None
    if "set" in sel and sel["set"].smids:
        # a set by SM, which the run resolves (docs/SASS_TRACE.md §9 "A set by SM")
        wpb = max(1, (block[0] * block[1] * block[2] + 31) // 32)
        try:
            chosen = sel["set"].checked(grid[0] * grid[1] * grid[2], wpb)
            first_warp, n_warps = validate_warps(0, chosen.count)
        except warp_select.WarpSelectError as e:
            return req400(str(e), e.code)
        except SasstraceError as e:
            return req400(f"the set holds {chosen.count} warps (SMs times warps in a block): {e}", "bad_warps")
        if not chosen.one_block_per_sm and "blocks_per_sm" not in _set_keys(body.get("warps")):
            return req400("the SASS trace of a set by SM rests on one block running on each SM, so say so: "
                          "add one_block_per_sm: true to 'warps' (one_block_per_sm=true in its text form). A "
                          "launch that puts two traced blocks on an SM then refuses instead of returning "
                          "their mix", "warps_one_block_per_sm_unstated")
        if chosen.blocks_per_sm != 1:
            return req400("the SASS trace keeps one block on each SM (an SM's rings are found by the SM "
                          "alone), and 'warps' asks for blocks_per_sm "
                          f"{chosen.blocks_per_sm}: give one_block_per_sm: true, which a launch that "
                          "puts two traced blocks on an SM refuses; the CUDA trace (op `trace`) keeps "
                          "several blocks an SM", "warps_blocks_per_sm_unsupported")
        sm_set, named = (chosen.smids, chosen.in_block), chosen.describe()
    elif "set" in sel:
        wpb = max(1, (block[0] * block[1] * block[2] + 31) // 32)
        try:
            chosen = sel["set"].checked(grid[0] * grid[1] * grid[2], wpb)
            ids = chosen.global_warps(wpb)
            first_warp, n_warps = validate_warps(ids[0], len(ids))
        except warp_select.WarpSelectError as e:
            return req400(str(e), e.code)
        except SasstraceError as e:
            return req400(f"the set names {len(ids)} warps: {e}", "bad_warps")
        named = chosen.describe()
        # a set whose warps are one run is a range, and builds and reads as one
        if ids[-1] - ids[0] + 1 != len(ids):
            warp_ids = ids
    if "cta" in sel:
        got, why = warps_of_cta(sel, grid, block)
        if why is not None:
            return req400(why, "warps_outside_launch")
        first_warp, n_warps = got
        try:
            first_warp, n_warps = validate_warps(first_warp, n_warps)
        except SasstraceError as e:
            return req400(str(e), "bad_warps")
    if address_map:
        # every warp, and no ring: the plan sizes the map's bitmaps to the budget instead (§3e)
        first_warp, n_warps = 0, _runner.warps_of_launch({"grid": list(grid), "block": list(block)})
        ring_bytes, ring_cut, ring_auto, table_warps = RING_MIN_BYTES, None, False, 0
    elif whole_blocks:
        try:
            n_warps, ring_bytes, ring_cut = log_warps(grid, block, readback_bytes, body.get("ring_bytes"))
        except SasstraceError as e:
            return req400(str(e), e.code if e.code == "sasstrace_no_budget" else "bad_request")
        first_warp, ring_auto, table_warps = 0, body.get("ring_bytes") is None, 0
    else:
        fit, err = _fit_ring(body, sel, grid, block, n_warps, readback_bytes, warp_ids, sm_set)
        if err is not None:
            return err
        ring_bytes, n_warps, ring_cut, ring_auto, table_warps = fit
    nthreads = grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2]
    total_warps = _runner.warps_of_launch({"grid": list(grid), "block": list(block)})
    if sm_set is None and first_warp + n_warps > total_warps:
        return req400(f"warps {first_warp}..{first_warp + n_warps - 1} are outside "
                       f"the launch, which has {total_warps} warp(s)", "warps_outside_launch",
                       hint="POST /api/launch_preview {name, function, verb: 'sass_trace'} "
                            "shows the launch this artifact would use")
    from .run import serve_entry_args
    with stages.span("entry_args"):
        entry, symbol, args_spec, meta, dims, err = serve_entry_args(
            cfg, name, base, function, nthreads, body.get("dims"), stage="sass_trace")
    if err is not None:
        return err
    plan_wire = res.plan or {}
    # an imported kernel (docs/IMPORT_BINARY.md §8.8): its [param_bytes] plan
    from . import import_verbs as _iv
    args_spec, meta, err = _iv.plan_rows(cfg, name, function, entry, args_spec,
                                         meta, plan_wire, verb="sass_trace")
    if err is not None:
        return err
    # The guards read the working copy's source, which is not a saved state's, so a state traced
    # from look meets a fault in its base run instead, as its ktime does.
    fault = (_launch_would_fault(cfg, name, symbol, shmem, block, body.get("block") is None)
             if look is None else None)
    if fault is not None:
        return req400(fault[0], fault[1], hint=fault[2])
    def from_look(spec, params):
        if look is None or entry.get("import"):
            return None
        return look_measure.signature_refusal(look, cfg, name, entry, symbol, function,
                                              spec, params, plan_wire.get("expected"))
    step, err = launch_arguments(cfg, args_spec, meta, verb="sass_trace", args=body.get("args"),
                                 inp=body.get("input"), plan=plan_wire,
                                 layers=getattr(res, "input_layers", None),
                                 after_inputs=from_look)
    if err is not None:
        return err
    args_spec, meta, eff_inputs, pack_note = step.spec, step.meta, step.inputs, step.pack_note
    # the subject's own bytes, before instrumentation, read once and held to what the gate passed,
    # the patch's record, the saved state's descriptor or an expected version: what the trace is
    # built from
    from .run import read_capture_subject
    cubin_bytes, refusal = read_capture_subject(held, verb="sass_trace")
    if refusal is not None:
        return refusal
    row_spans = blocks_info = None
    if blocks_ask is not None:
        with stages.span("sass_blocks"):
            row_spans, blocks_info, why = _sblocks.resolve(
                cfg.data_dir, name, symbol, cubin_path, blocks_ask, patches=pj, pid=pid)
        if why is not None:
            return req400(why, "sass_blocks_unavailable")
    if ranges is not None:
        # with sass_blocks too, the rows both name, as range with sass_blocks records the rows both name
        row_spans = ranges if row_spans is None else _spans_within(ranges, row_spans)
        if not row_spans:
            return req400("'ranges' share no row with the __sass__ blocks' rows", "bad_range")
    refusal = _long_function_refusal(cubin_bytes, symbol, rows_range, row_spans)
    if refusal is not None:
        return refusal
    # §3e: the map's buffers (each plain buffer argument's pointer parameter and bytes) and the block's shared
    # window, from the cubin and the arguments this run passes
    amap_spec = (_addrmap.spec_of(cubin_bytes, symbol, args_spec, {"shmem": shmem}, readback_bytes)
                 if address_map else None)
    # a warpgroup-MMA kernel is traced by whole warpgroups (wgmma is
    # .sync.aligned over 4 warps); a range splitting a group refuses
    try:
        wg_note = None
        if warp_ids is not None or sm_set is not None:
            # before the build, as a range's check is; a set by SM takes the same warps of each block
            _sslots.warpgroup_set_check(_driver.function_texts(cubin_bytes, symbol) or [], block,
                                        warp_ids if sm_set is None else sm_set[1])
        elif not address_map:                   # a map takes every warp, so no group splits
            first_warp, n_warps, wg_note = _sslots.warpgroup_selection(
                _driver.function_texts(cubin_bytes, symbol) or [], block, first_warp,
                n_warps, given=body.get("warps") is not None)
        if wg_note:
            ring_bytes, n_warps, again = _runner.fit_capture(body.get("ring_bytes"), n_warps,
                                                             readback_bytes)
            ring_cut = again or ring_cut
    except SasstraceError as e:
        return req400(str(e), "bad_warps" if e.code == "sasstrace_selection" else e.code)
    # §2: a loop-free program's automatic ring stops where its buffer would leave the inline return
    ring_inline = _runner.inline_ring(n_warps, table_warps) if ring_auto else None
    # the captured parameter buffer, last, once every buffer size is final
    err, pb_block = _iv.param_bytes_row(
        cfg, name, symbol, entry, args_spec, meta, plan_wire,
        cubin=cubin_bytes, judged=judged, grid=grid, block=block, shmem=shmem,
        cooperative=cooperative)
    if err is not None:
        return err
    # The plan's cluster rides the bytes the trace is built from and launches, as a run, ktime and a profile
    # carry it (docs/IMPORT_BINARY.md §8.7): a cubin that declares none gets it, and one compiled for
    # another refuses as it does there. The gated bytes stay the build the trace says it measured.
    cluster, err = _iv.plan_cluster(plan_wire, grid, cooperative)
    if err is not None:
        return err
    gated = cubin_bytes
    cubin_bytes, cluster_info, err = _iv.cluster_cubin(gated, symbol, cluster, grid)
    if err is not None:
        return err
    # the worker's per-launch buffer cap, before the build rather than after it
    cap = (_kr_pre.buffer_cap_refusal(args_spec, own="the trace buffer")
           or _kr_pre.kernel_params_cap_refusal(args_spec,
                                                own="the trace buffer"))
    if cap is not None:
        return _refusal({"name": name, "function": function}, "request",
                        _driver.ktime_to_sasstrace(cap), t_op)
    launch = {"grid": list(grid), "block": list(block), "shmem": shmem}
    if "gpu_count" in plan_wire:
        launch["gpu_count"] = plan_wire["gpu_count"]
    if "multi_gpu" in plan_wire:
        launch["multi_gpu"] = plan_wire["multi_gpu"]
    if "exec" in plan_wire:
        launch["exec"] = dict(plan_wire["exec"])
    # a cooperative grid must be resident at once: the plan checks the kit's registers
    residency = {}
    if cluster is not None:
        launch["cluster"] = cluster
    if cooperative:
        launch["cooperative"] = True
        from .run import num_sms_for
        ns, ns_why = num_sms_for(gpu_type, exec_side=plan_wire.get("exec"), residency=True)
        if ns is None and "exec" in plan_wire:
            # the residency proof needs the locality domain's SM count
            return 409, {"name": name, "function": function, "ok": False, "stage": "exec-side",
                         "code": "exec_side_num_sms", "error": ns_why, "elapsed_ms": _ms(t_op)}
        residency = {"cooperative": True, "num_sms": ns}
    if plan_wire.get("launch_attrs"):
        # the plan's cluster and L2 launch keys (launch_attrs.py): every launch of the trace sets them
        launch["launch_attrs"] = dict(plan_wire["launch_attrs"])
    stack_version = "frozen" if look is not None else f"p{pid}" if pid else "original"
    # §7: what fixes the records a capture writes (the build, its launch, its resolved arguments and inputs, the
    # rows it records and the warps), so the size chip compares a plan with the capture on screen exactly; the ring,
    # keep and how results are read back or checked change only what is kept or compared
    recording_key = hashlib.sha256(json.dumps({
        "cubin": hashlib.sha256(cubin_bytes).hexdigest(), "symbol": symbol, "arch": arch, "launch": launch,
        "args": [{k: v for k, v in a.items() if k not in _NOT_RECORDING} if isinstance(a, dict) else a
                 for a in (args_spec or [])],
        "inputs": eff_inputs, "param_bytes": pb_block, "warps": warp_ids or [first_warp, n_warps],
        **({"warp_set": True} if warp_ids else {}),
        **({"warp_sms": [list(sm_set[0]), list(sm_set[1])]} if sm_set else {}), "profile": profile,
        "rows_range": rows_range, "row_spans": row_spans, "reads": reads, "capture_mode": capture_mode,
        "fence": fence, "residency": residency, **({"address_map": True} if address_map else {})},
        sort_keys=True, default=str).encode()).hexdigest()[:20]
    subject = {"name": name, "function": function, "symbol": symbol, "patch_id": pid, "recording_key": recording_key,
               "stack_version": stack_version, "launch": launch,
               "launch_from": launch_from, "stored_launch": stored_used,
               **({"param_bytes": pb_block} if pb_block else {}),
               "warps": _warps_reply(first_warp, n_warps, warp_ids, named),
               **({"warps_default": True} if sel.get("default") and not (address_map or address_log) else {}),
               **({"warps_note": wg_note or default_note} if wg_note or default_note else {}),
               # what the read-back budget cut, in words (sasstrace/runner.py fit_capture)
               **({"readback_cut": {"words": ring_cut}} if ring_cut else {}),
               **({"selected": {"cta": sel["cta"], "warp": sel["warp"]}}
                  if "cta" in sel else {}),
               "capture_mode": capture_mode, "fence": fence,
               "ring_bytes": ring_bytes, "reads": reads,
               # §3c: each asked block's rows [[lo, hi), ...], or why it is not recorded
               **({"sass_blocks": blocks_info} if blocks_info is not None else {}),
               # which records a full ring keeps, and whether the capture mode chose it (§2)
               "keep": keep, **({"keep_default": True} if body.get("keep") is None else {}),
               # the budget the buffer was sized in, and whether it is the default (§2)
               "readback_bytes": _readback_effective(readback_bytes),
               **({"readback_default": True} if readback_asked is None else {}),
               **plan_reply_of(res), **launch_plan_reply(res),
               **plan_args_renamed(meta, plan_wire),
               **plan_versions.mismatch_reply(cfg, name, symbol, plan_wire, look, pid,
                                              launch, "sass_trace", launch_from=launch_from)}
    if address_map:
        # a map keeps no ring and records no register, so the trace's ring and read fields say nothing
        for k in ("ring_bytes", "reads", "keep", "keep_default"):
            subject.pop(k, None)
        subject["address_map"] = True
    if address_log:
        subject["address_log"] = True
    if plan_only:
        t0 = time.monotonic()
        try:
            prepared = _driver.plan_instrumentation(
                cubin_bytes, symbol, arch=arch, grid=grid, block=block,
                ring_bytes=ring_bytes, profile=profile, rows_range=rows_range,
                fence=fence, crash=capture_mode == "crash", reads=reads, keep=keep,
                row_spans=row_spans, ring_auto=ring_auto, ring_inline=ring_inline,
                warp_table="sm" if sm_set else bool(warp_ids), addrmap=amap_spec,
                address_log=address_log, **residency)
        except (SasstraceError, KtimeError, budget_clock.ToolFailure) as e:
            return _refusal(subject, "sass_trace-plan", e, t0,
                            **_stop_fields(e, stages.current_phase(), t_op, body))
        layout = Layout(ring_bytes=prepared.layout.ring_bytes, n_warps=n_warps,
                        profile=prepared.profile, keep=keep,
                        table_warps=prepared.layout.table_warps, sm_table=prepared.layout.sm_table,
                        addrmap_bytes=prepared.layout.addrmap_bytes)
        subject.update({"buffer_bytes": layout.buf_bytes} if address_map else _ring_reply(layout))
        if blocks_info is not None:
            subject["sass_blocks"] = _blocks_recorded(blocks_info, prepared.slots, reads)
        summary = prepared.summary()
        summary["buffer_bytes"] = layout.buf_bytes
        # §7: what the run will cost, before it runs
        summary["cost"] = prepared.cost(n_warps, _readback_effective(readback_bytes))
        return 200, {**subject, "ok": True, "stage": "sass_trace-plan",
                     "elapsed_ms": _ms(t0), "plan": summary}
    ok, cfg_why = _mcp.configured()
    if not ok:
        cfg_why, cfg_hint = kbox_client.unconfigured_words(cfg_why)
        return 200, {**subject, "ok": False, "stage": "mcp-config",
                     "error": "/api/sass_trace runs on a GPU through the KernelBox "
                              f"MCP boundary, which is not configured: {cfg_why}",
                     "hint": cfg_hint}
    # a GPU this boundary cannot run, known before the build
    why = kbox_client.gpu_type_refusal(gpu_type)
    if why is not None:
        return 200, {**subject, "ok": False, "stage": "gpu-type",
                     "code": "gpu_type_not_selectable", "error": why}
    # and a cubin the selected GPU cannot load (the run's preflight)
    from .run import apply_sm_side, name_the_pin, preflight_refusal
    pre = name_the_pin(preflight_refusal(gpu_type, cubin_path), launch_from)
    if pre is not None:
        return 200, {**subject, **pre, "code": "cubin_arch_mismatch"}
    with stages.span("sm_side"):
        # a worker on another chip than the map's measures its own, checked after the run
        err, sm_side_uuid = apply_sm_side(cfg, args_spec, meta, eff_inputs, gpu_type,
                                          in_place=True)
    if err is not None:
        return err
    launches = []
    art_dir = os.path.join(cfg.workdir, name)
    os.makedirs(art_dir, exist_ok=True)
    workdir = op_workdir(art_dir, "sasstrace", body.get("keep_work", False))
    run_id = new_run_id()
    build_ms = run_ms = None
    t0 = time.monotonic()
    try:
        # the build memo (sasstrace/memo.py): the same inputs load the build already done
        planning = dict(arch=arch, grid=list(grid), block=list(block), ring_bytes=ring_bytes,
                        profile=profile, rows_range=list(rows_range) if rows_range else None,
                        **({"fence": fence} if fence != "none" else {}),
                        **({"crash": True} if capture_mode == "crash" else {}),
                        reads=reads, keep=keep,
                        **({"row_spans": [list(s) for s in row_spans]} if row_spans else {}),
                        **({"ring_auto": True, "ring_inline": ring_inline} if ring_auto else {}),
                        # a set of warps: the prologue reads a header entry a warp (model.Layout)
                        **({"warp_table": "sm" if sm_set else True} if warp_ids or sm_set else {}),
                        # the map's buffers and room decide its region and granularity, so they key the build
                        **({"addrmap": _addrmap.spec_key(amap_spec)} if amap_spec else {}),
                        **residency)
        material = _smemo.key_material(cubin_bytes, symbol, planning)
        loaded = _smemo.load(_smemo.memo_dir(cfg.workdir), material, workdir)
        if loaded is not None:
            build = loaded.build
            build_memo = {"hit": True, "key": loaded.key, "built_at": loaded.built_at}
        else:
            preboot.start(gpu_type)                 # the GPU's boot runs beside the build
            build = _driver.build_instrumented(
                cubin_bytes, symbol, arch=arch, grid=grid, block=block, workdir=workdir,
                ring_bytes=ring_bytes, profile=profile, rows_range=rows_range,
                keep_work=True, fence=fence, crash=capture_mode == "crash", reads=reads,
                keep=keep, row_spans=row_spans, ring_auto=ring_auto, ring_inline=ring_inline,
                warp_table="sm" if sm_set else bool(warp_ids), addrmap=amap_spec,
                address_log=address_log, **residency)
            key = _smemo.store(_smemo.memo_dir(cfg.workdir), material, build)
            build_memo = {"hit": False, "key": key}
        build_ms = _ms(t0)
        # the ring the build chose (§2): the reply, the run record and the run's buffer all use it
        ring_bytes = build.ring_bytes
        built_map = getattr(build, "addrmap", None)
        built = Layout(ring_bytes=ring_bytes, n_warps=n_warps, profile=build.profile,
                       keep=getattr(build, "keep", None) or "newest",
                       table_warps=getattr(build, "table_warps", 0), sm_table=getattr(build, "sm_table", False),
                       addrmap_bytes=built_map.region_bytes if built_map is not None else 0)
        # a map keeps no ring, so its reply says the buffer's bytes alone, as its plan_only reply does
        subject.update({"buffer_bytes": built.buf_bytes} if address_map else _ring_reply(built))
        if blocks_info is not None:
            subject["sass_blocks"] = _blocks_recorded(blocks_info, build.slots, reads)
        if launch.get("cooperative"):
            # a memo build is checked against this grid again, so a 720 is known now
            why = _runner.residency_words(build.kit, launch, arch,
                                          residency["num_sms"], certain=True)
            if why is not None:
                raise SasstraceError("sasstrace_regcount", why)
        t1 = time.monotonic()
        preboot.release()                           # the trace's own batch keeps the container now
        l2_state, l2_wire, l2_note = mcp_exec.l2_start_request(
            l2_asked, what="the SASS trace")
        # warm = the kernel's normal run: the base cubin with its own params
        warm_kernel = (mcp_exec.WarmKernel(bytes(cubin_bytes),
                                           getattr(build, "function", symbol),
                                           dict(launch),
                                           mcp_exec.kernel_param_count(args_spec))
                       if l2_state == "warm" else None)
        with mcp_exec.l2_start_scope(l2_wire, warm_kernel=warm_kernel):
            if capture_mode == "crash":
                outcome = _runner.run_crash(build, launch, args_spec,
                                            first_warp=first_warp, n_warps=n_warps,
                                            gpu_type=gpu_type, eval_timeout_s=float(timeout_s),
                                            readback_bytes=readback_bytes, meta=meta,
                                            launches=launches, warp_ids=warp_ids, sm_set=sm_set)
            else:
                outcome = _runner.run_build(build, cubin_bytes, launch, args_spec,
                                            first_warp=first_warp, n_warps=n_warps,
                                            gpu_type=gpu_type, eval_timeout_s=float(timeout_s),
                                            readback_bytes=readback_bytes, meta=meta,
                                            launches=launches, warp_ids=warp_ids, sm_set=sm_set)
        if l2_note:
            outcome.warnings.append(l2_note)
        if sm_set:
            # what the run resolved, for the run record, the list and the reply as for the document
            subject["warps"] = {**subject["warps"], "ids": list(outcome.layout.warp_ids), "sms": outcome.sms}
        # a crash-mode launch that stopped returns no echo of the prep
        l2_rec = mcp_exec.l2_start_record(l2_wire, echoed=outcome.stopped is None)
        # every launch must have read its own chip's map, as run holds them
        err, sm_side_entry = smside_ops.checked_capture(
            getattr(cfg, "data_dir", None), gpu_type, sm_side_uuid, launches, args_spec)
        if err is not None:
            return err
        run_ms = _ms(t1)
        publication.update(run_id=run_id, publication_state="partial")
        # the deadline refusal rebuilds its reply from the publication alone
        if subject.get("launch_plan_mismatch"):
            publication["launch_plan_mismatch"] = subject["launch_plan_mismatch"]
    except (SasstraceError, KtimeError, budget_clock.ToolFailure) as e:
        phase = stages.current_phase()          # before it closes
        stages.phase_end()
        note = _defaulted_args_note(e, launch_from)
        hint = note or (getattr(e, "detail", None) or {}).get("hint")
        return 200, {**subject, "ok": False, "stage": "sass_trace", "code": e.code,
                     "error": str(e) + (f". {note}" if note else ""),
                     **_stop_fields(e, phase, t_op, body),
                     **({"hint": hint} if hint else {}),
                     "detail": getattr(e, "detail", {}) or {},
                     **_kernel_stopped(e, capture_mode),
                     "elapsed_ms": _ms(t_op), "build_ms": build_ms, **publication}
    finally:
        preboot.finish()
        if not body.get("keep_work"):
            shutil.rmtree(workdir, ignore_errors=True)
    stages.progress("persisting", "document, records, run record")
    t3 = time.monotonic()
    doc = build_document(build, outcome, subject, arch=arch, gpu_type=gpu_type,
                    num_lanes=LANES, l2_start=l2_rec["l2_start"])
    doc.update(l2_rec)
    if warm_kernel is not None:
        doc["l2_warm"] = mcp_exec.l2_warm_record(warm_kernel)
    doc["build_memo"] = build_memo
    # the cubin that ran, kept in a capture of this run (a saved state's trace keeps none, as its
    # ktime does)
    if look is None:
        doc["cubin_file"] = captures.cubin_ref(run_id, build.cubin)
    doc["pack_note"] = pack_note
    if cluster_info:
        doc["cluster_injected"] = cluster_info["cluster"]
    # which build this trace measured: the gated bytes and their version
    measured = measured_build(cfg, name, pid, gated, cubin_bytes if cluster_info else None)
    if look is not None:
        measured.update({k: v for k, v in look.record().items() if k != "version_id"})
    elif held.expect is not None:
        # a checked request traced its state's bytes, even if a build moved the alias since
        measured["measured_version_id"] = held.expect.vid
    doc.update(measured)
    if sm_side_entry is not None:
        doc["sm_side"] = sm_side_entry
    from .run import page_side_in_effective
    if page_side_in_effective(eff_inputs):
        # the traced launch's tables, verified with its result
        doc["page_side"] = {
            "params": [e["param"] for e in eff_inputs
                       if e.get("pattern") in ("page_side", "side_hash")],
            "traced": (outcome.provenance or {}).get("page_side")}
    # The document and the compressed records are the run's capture item, published after the run that
    # owns it; the run's row and the document name both files where they are inside it.
    version_id = look.vid if look is not None else artifact_version_id(cfg, name)
    with captures.run_capture(cfg.data_dir, run_id, captures.SASSTRACE, kernel=name) as st:
        rel_doc, rel_bin = st.ref(SASSTRACE_DOC), st.ref(SASSTRACE_RECORDS)
        doc["records_file"] = rel_bin
        stored, doc["records_encoding"] = _decode.stored_records(outcome.raw)
        st.add(SASSTRACE_RECORDS, stored)
        st.add(SASSTRACE_DOC, json.dumps(doc, separators=(",", ":")).encode())
        persist_run_record(cfg, {
            "kind": RUN_KIND, "artifact": name, "function": function,
            "symbol": symbol, "patch_id": pid, "stack_version": stack_version, "ok": True, "version_id": version_id,
            **measured, "runner": RUNNER_NAME, "gpu_type": gpu_type,
            "gpu": (outcome.provenance or {}).get("gpu"), "launch": launch,
            "launch_from": launch_from, "stored_launch": stored_used,
            **({"launch_plan_mismatch": subject["launch_plan_mismatch"]} if subject.get("launch_plan_mismatch") else {}),
            "warps": subject["warps"], "ring_bytes": ring_bytes,
            **({"address_map": True} if address_map else {}),
            **({"address_log": True} if address_log else {}),
            "capture_mode": capture_mode, "l2_start": l2_rec["l2_start"],
            **({"stopped": {k: v for k, v in outcome.stopped.items()
                            if k in ("trigger", "error", "timeout_s")}}
               if outcome.stopped else {}),
            "profile": build.profile, "sasstrace_file": rel_doc, "records_file": rel_bin,
            "headline": doc["summary"]["headline"],
            "elapsed_ms": _ms(t_op), "build_ms": build_ms, "run_ms": run_ms,
        }, run_id=run_id)
    # named only once the capture is there: a deadline before it lands keeps neither, and a run
    # removed meanwhile keeps no capture
    kept = st.doc is not None
    if kept:
        publication["sasstrace_file"] = rel_doc
        if look is None:
            keep_run_cubins(cfg, name, run_id, [build.cubin])
    else:
        doc = {k: v for k, v in doc.items() if k != "records_file"}
    stages.phase_end()
    # a set by SM learns its warps from the run, so its first page is its first traced warp's
    paged = _page_of(outcome.decoded, None if sm_set else first_warp, lanes, 0, first_limit, page_opts, doc)
    out = {**subject, "ok": True, "stage": "sass_trace", "run_id": run_id,
           **_lost_of(outcome.decoded, doc, readback_bytes),
           "version_id": version_id, **measured, "gpu_type": gpu_type,
           "execution": outcome.provenance or {},
           "elapsed_ms": _ms(t_op), "build_ms": build_ms, "run_ms": run_ms,
           "persist_ms": _ms(t3), "sasstrace": doc if want_doc else _slim_document(doc),
           **({"untraced": doc["untraced"]} if doc.get("untraced") else {}),
           **paged,
           # the .json document and the compressed records, in the run's capture
           **({"sasstrace_file": rel_doc, "records_file": rel_bin} if kept else
              {"persisted": False, "persist_note": _NOT_KEPT})}
    if want_doc:
        out["runs"] = _run_listing(_sasstrace_rows(cfg, name, None, None, load_runs(cfg, name)), cfg)
    return 200, out


def _readback_effective(readback_bytes: Optional[int]) -> int:
    """The read-back budget a capture runs under: the request's (or the default's), else
    the server's."""
    from .. import abi as _abi
    with _abi.readback_budget(readback_bytes):
        return _kr_pre.readback_budget_bytes()


_NOT_KEPT = ("the run was removed before its trace was kept (a delete of the kernel ran "
             "meanwhile), so nothing of this capture is stored: the reply holds it")


def l2_start_refusal(value, capture_mode: str) -> Tuple[Optional[str], Optional[str]]:
    """``l2_start`` -> ``(value, None)``, or ``(None, why)`` for an unknown state
    or ``warm`` in crash mode (its kernel faults or hangs in the warm launch too).
    Shared with the CLI."""
    if value is None:
        return None, None
    from rsi_core.l2_policy import resolve_l2
    try:
        state, _mode = resolve_l2({"l2_start": value}, label="sass_trace")
    except ValueError as e:
        return None, str(e)
    if state == "warm" and capture_mode == "crash":
        return None, ("l2_start 'warm' launches the kernel once before the traced "
                      "launch, and crash mode is for a kernel that faults or hangs: "
                      "ask full-clean, full-dirty or none")
    return value, None


def build_document(build, outcome, subject: dict, *, arch: str, gpu_type: str,
              num_lanes: int, l2_start: Optional[str] = None) -> dict:
    facts = build.facts
    traces = []
    total_records = 0
    for w in outcome.decoded.warps:
        traces.append({"warp": w.warp, "idx": w.idx, "seen": w.seen,
                       "total": w.total, "lost": w.lost, "records": len(w.records),
                       "notes": list(w.notes)})
        total_records += len(w.records)
    seen = sum(1 for w in outcome.decoded.warps if w.seen)
    lost = sum(w.lost for w in outcome.decoded.warps)
    stopped = getattr(outcome, "stopped", None)
    headline = (_headline(total_records, seen, len(traces), len({s.row for s in build.slots}), bool(stopped))
                + (_lost_words(lost, outcome.layout, bool(stopped)) if lost else "")
                + _cut_clause(subject))
    am = getattr(outcome, "addrmap", None)
    if am:
        moved = sum(b[s]["bytes"] for b in am["buffers"] for s in ("read", "write"))
        headline = (f"address map of {am['warps']['of']:,} warps: {moved:,} buffer bytes read or written over "
                    f"{len(am['buffers'])} buffer(s), {am['list']['count']:,} access(es) outside them"
                    + (f", {am['tma']['expanded']:,} of {am['tma']['count']:,} TMA copies expanded"
                       if (am.get("tma") or {}).get("count") else "")
                    + (f", a bit per {am['k']} bytes" if am["k"] > 1 else ""))
    if stopped:
        headline = stopped_headline(stopped) + " — " + headline
    return {
        "schema": SCHEMA, "artifact": subject["name"], "kernel": subject["function"],
        "function": subject["function"], "symbol": subject["symbol"], "arch": arch,
        "gpu_type": gpu_type, "launch": subject["launch"], "profile": build.profile,
        "patch_base": subject["patch_id"], "stack_version": subject["stack_version"],
        "recording_key": subject.get("recording_key"),
        "ring": {"bytes": build.ring_bytes, "slots": outcome.layout.slots,
                 "slot_bytes": outcome.layout.slot_bytes,
                 "guard_bytes": outcome.layout.guard_bytes,
                 # a set of warps: the header holds an entry a grid warp (model.Layout.header)
                 **({"table_warps": outcome.layout.table_warps} if outcome.layout.table_warps else {}),
                 **({"sm_table": True} if outcome.layout.sm_table else {}),
                 # an address map's region, between the header and the status records (§3e)
                 **({"addrmap_bytes": outcome.layout.addrmap_bytes} if outcome.layout.addrmap_bytes else {}),
                 # first: the first kept_per_warp records stay; newest: the ring rolls over (§2)
                 "keep": outcome.layout.keep, "kept_per_warp": outcome.layout.kept,
                 # how the ring was chosen (ring_why's words) and why
                 "why": getattr(build, "ring_why", None) or "asked",
                 "note": getattr(build, "ring_note", None) or ""},
        # a set's ids and words ride with the range (the CLI's subject names no warps)
        "warps": {**(subject.get("warps") or {}), "first": outcome.first_warp, "count": outcome.n_warps,
                  # a set by SM: the warp of each ring as the run resolved it (null: no block took
                  # it), and which block ran on each chosen SM
                  **({"ids": list(outcome.layout.warp_ids), "sms": outcome.sms}
                     if outcome.layout.sm_table else {})},
        "registers": build.kit.record(),
        "identity": {k: v for k, v in build.identity.items()
                     if k in ("kept", "inserted", "gained_waits", "regcount", "copy_words",
                              "jump_tables")},
        "rows": build.rows_table(),
        # the dead profile's records no register was dead for (sasstrace/sites.py): not traced, so a
        # row listed here wrote values the trace does not show, not a row that never ran
        **({"untraced": list(build.untraced)} if getattr(build, "untraced", None) else {}),
        # the places the dead profile spilled live registers at, and the frame bytes it added (ktime D19)
        **({"spill": dict(build.spill)} if getattr(build, "spill", None) else {}),
        "traces": traces,
        "summary": {"headline": headline, "records": total_records, "lost": lost,
                    "warps_seen": seen, "slots": len(build.slots)},
        "numeric": {k: v for k, v in (outcome.numeric or {}).items()
                    if k in ("compared", "partial", "head_only", "base_self", "unchecked",
                             "not_read")},
        **({"guard": outcome.decoded.guard} if outcome.decoded.guard else {}),
        "run_provenance": outcome.provenance,
        # a set by SM's idle SMs lead: the page shows the first eight warnings, and this one says
        # the capture holds fewer warps than were asked for
        "warnings": _idle_sm_warning(outcome) + list(build.warnings) + list(outcome.warnings),
        "plan": build.plan_summary,
        "new_pcs": build.new_pcs, "pc_map": {str(k): v for k, v in build.pc_map.items()},
        "sass_identity": {"arch": arch,
                          "instructions": [[a, f"{ic:032x}"]
                                           for a, ic in zip(facts.addrs, facts.ics)]},
        "operation_timeouts": outcome.operation_timeouts,
        "capture_mode": subject.get("capture_mode", "checked"),
        **({"l2_start": l2_start} if l2_start is not None else {}),
        "fence": getattr(build, "fence", "none"),
        # what the read records hold (§3b): {asked, mode, rows, records, addresses?, why?}
        **({"reads": dict(build.reads)} if getattr(build, "reads", None) else {}),
        # §3c: the blocks the request asked for, each with its rows or why it was not recorded
        **({"sass_blocks": subject["sass_blocks"]} if subject.get("sass_blocks") is not None else {}),
        # §3e: an address map's run: every buffer's and the shared window's read and write ranges, the list,
        # and the memory rows it did not follow, with why
        **({"addrmap": {**outcome.addrmap, "rows": dict(getattr(build, "addrmap_rows", None) or {}),
                        "region": {"off": outcome.layout.addrmap_off, "bytes": outcome.layout.addrmap_bytes,
                                   "log2k": build.addrmap.log2k, "map": build.addrmap.record()}}}
           if getattr(outcome, "addrmap", None) else {}),
        **({"stopped": stopped} if stopped else {}),
        # what the kernel printed, base and traced run, each None when nothing was captured
        "stdout": dict(getattr(outcome, "stdout", None) or {}),
    }


def stopped_headline(stopped: dict) -> str:
    """One sentence for how a crash-mode launch stopped."""
    import re
    ws = stopped.get("warps") or []
    if stopped.get("trigger") == "error":
        err = str(stopped.get("error") or "")
        m = re.search(r"CUDA_ERROR_[A-Z_]+", err)
        head = f"CRASH ({m.group(0) if m else err[:80] or 'the launch failed'})"
    else:
        states = {}
        for w in ws:
            states[w["state"]] = states.get(w["state"], 0) + 1
        head = (f"HANG past the {stopped.get('timeout_s')} s watchdog ("
                + ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(states.items()))
                + ")")
    lasts = [w for w in ws if w.get("last")]
    if lasts:
        w = lasts[0]
        last = w["last"]
        nxt, sus = last.get("next"), last.get("suspects") or []
        if last.get("before"):
            # its newest record is a read (§3b): the warp reached this row; it had not run it only where
            # the row writes a record after it runs (not_run), which a store does not
            head += (f"; warp {w['warp']} reached {last['pc']:#x} {last['sass']} and recorded what it "
                     "reads" + (", without running it" if last.get("not_run") else ""))
        else:
            head += f"; warp {w['warp']} last wrote at {last['pc']:#x} {last['sass']}"
        if stopped.get("trigger") == "error" and sus:
            # One of the memory rows ahead faulted only if this warp is the one that faulted: the
            # error names no warp, and a traced warp may just have stopped (lesson 03-03's warp
            # 31, which is block 3's warp 7, when block 0's load faulted).
            head += (f", then the fault if this warp faulted: {sus[0]['pc']:#x} {sus[0]['sass']}"
                     if len(sus) == 1
                     else f", then the fault if this warp faulted, in one of {len(sus)} accesses: "
                          + ", ".join(f"{a['pc']:#x} {a['sass']}" for a in sus[:2]))
        elif nxt and last.get("before") and nxt.get("pc") == last.get("pc"):
            # the row it reached is its next; name the one after it (hang_bar: the BAR.SYNC that hangs)
            after = (last.get("ahead") or [])[1:2]
            if after:
                head += f", then {after[0]['pc']:#x} {after[0]['sass']}"
        elif nxt:
            head += f", next {nxt['pc']:#x} {nxt['sass']}"
        if len(lasts) > 1:
            head += f" (+{len(lasts) - 1} more warp(s))"
    return head


_DEC_CACHE_MAX = 4
_DEC_CACHE: "collections.OrderedDict[str, dict]" = forksafe.fresh(collections.OrderedDict())
_DEC_LOCK = forksafe.fresh(threading.Lock())
_MEMO_EPOCH = 0


def _sasstrace_rows(cfg: _OpConfig, name, function, patch_id, runs) -> list:
    rows = [e for e in runs if isinstance(e, dict) and e.get("kind") == RUN_KIND
            and e.get("ok") is True and isinstance(e.get("sasstrace_file"), str)
            and (name is None or e.get("artifact") == name)
            and (patch_id is None or e.get("patch_id") == patch_id)]
    from .ktime_get_ops import spelling_match
    same = spelling_match(rows, function)
    rows = [e for e in rows if same(e)]
    rows.reverse()
    return rows


_FAILED_SHOWN = 5


def _failed_attempts(cfg: _OpConfig, name: str, function, patch_id=None) -> list:
    """The sass_trace runs of ``name`` that failed before anything was stored
    (serve/failed_runs.py), newest first, under the stored runs' filters."""
    from . import failed_runs
    got, _why = failed_runs.read(cfg.data_dir, kernels=(name,))
    out = []
    for r in reversed(got or []):
        if r.get("kind") != RUN_KIND or r.get("artifact") != name \
                or (function is not None and r.get("function") != function) \
                or (patch_id is not None and (r.get("patch_id") or 0) != patch_id):
            continue
        out.append({"failed_id": r.get("id"), "created_at": r.get("created_at"),
                    "function": r.get("function"), "stage": r.get("stage"),
                    "code": r.get("code"), "error": r.get("error"),
                    **({"plan_differs": r["plan_differs"]}
                       if isinstance(r.get("plan_differs"), list) else {}),
                    "verdict": failed_runs.verdict(r)})
        if len(out) >= _FAILED_SHOWN:
            break
    return out


def _run_listing(rows: list, cfg=None) -> list:
    if cfg is not None:
        from .run_gpu import with_capture_gpu
        rows = [with_capture_gpu(cfg, row) for row in rows]
    return [{"run_id": r.get("id"), "function": r.get("function"),
             "patch_id": r.get("patch_id"), "stack_version": r.get("stack_version"),
             "gpu_type": r.get("gpu_type"), "gpu": r.get("gpu"), "created_at": r.get("created_at"),
             "warps": r.get("warps"), "ring_bytes": r.get("ring_bytes"),
             "headline": r.get("headline"), "launch": r.get("launch"),
             # a saved state's trace from look is that state's, never the working copy's newest
             **({"measured_from": r["measured_from"],
                 "measured_version_id": r.get("measured_version_id")}
                if r.get("measured_from") else {}),
             **plan_versions.listed(r),
             **({"seeded": r["seeded"]} if r.get("seeded") else {})}
            for r in rows]


def _kept(cfg: _OpConfig, rel) -> bool:
    """Whether the file a run's row names is still kept (its capture live, the file there)."""
    path = captures.data_file(cfg.data_dir, rel)
    return path is not None and os.path.isfile(path)


def _stat_sig(path: str):
    from ..statkey import from_stat
    return from_stat(os.stat(path))


def _load_decoded(cfg: _OpConfig, row: dict, doc: dict):
    """The decoded records of a stored run, cached while the raw file is unchanged."""
    with _DEC_LOCK:
        epoch = _MEMO_EPOCH
    path = captures.payload_path(cfg.data_dir, row.get("records_file") or doc.get("records_file"))
    layout = Layout.of_document(doc)
    first_warp = int(doc["warps"]["first"])
    if doc.get("addrmap"):
        # an address map's run keeps no ring (§3e): the document holds the map, and no warp has records, as
        # the run's own decoded (runner.run_capture) has none
        return _decode.Decoded(first_warp=first_warp, n_warps=layout.n_warps, ring_bytes=layout.ring_bytes,
                               warps=[])
    partial = bool(doc.get("stopped"))
    # the cache key covers the decoding context, not just the file
    sig = (_stat_sig(path), layout, first_warp, partial, doc.get("records_encoding"))
    with _DEC_LOCK:
        ent = _DEC_CACHE.get(path)
        if ent is not None and ent["sig"] == sig:
            _DEC_CACHE.move_to_end(path)
            return ent["decoded"]
    with open(path, "rb") as f:
        raw = _decode.records_of(f.read(), doc)
    # a crash-mode capture is read the way the run did (§9)
    decoded = _decode.decode_buffer(raw, layout, first_warp=first_warp,
                                    profile=layout.profile, partial=partial)
    with _DEC_LOCK:
        if epoch != _MEMO_EPOCH:
            return decoded
        _DEC_CACHE[path] = {"sig": sig, "decoded": decoded}
        _DEC_CACHE.move_to_end(path)
        while len(_DEC_CACHE) > _DEC_CACHE_MAX:
            _DEC_CACHE.popitem(last=False)
    return decoded


def _page_of(decoded, warp: Optional[int], lanes: Optional[List[int]],
             offset: int, limit: int, opts: Optional[dict] = None,
             doc: Optional[dict] = None) -> dict:
    """One page of one warp's records as reply keys: ``{"page": ...}`` for
    ``columns``/``rows``, or ``{"page": header, "text": records}`` for
    ``jsonl``/``table``/``csv``. ``opts`` filters before the cut."""
    opts = opts or {"format": "columns", "keep": (None, None, None), "as_": None,
                    "collapse": False}
    keep = _page.record_filter(doc, *opts["keep"])
    pg = _page.page_of(decoded, warp, lanes, offset, limit, keep=keep, doc=doc)
    listed = bool(lanes)
    got = _page.encode(pg, opts["format"], doc, opts["as_"], opts["collapse"], listed=listed)
    if isinstance(got, dict):
        if opts["as_"] is not None:
            got["as"] = opts["as_"]
        return {"page": got}
    head = {k: v for k, v in pg.items() if k != "records"}
    if opts["as_"] is not None:
        head["as"] = opts["as_"]
    shown = _page.table_lanes(pg["lanes"], listed) if opts["format"] == "table" else pg["lanes"]
    if len(shown) < len(pg["lanes"]):
        # the header's `lanes` are the page's; a reader of the keys alone learns the table's cut
        head["table_lanes"] = shown
    if opts["format"] == "jsonl":
        got = got.split("\n", 1)[1]        # its first line repeats `page`
    return {"page": head, "text": got}


def _export_refusal(row: dict, doc: dict, export: str) -> Optional[Tuple[int, dict]]:
    """A run of another kind than ``export`` (EXPORTS) names refuses by name, before its records are read."""
    if export == "map" and not doc.get("addrmap"):
        return refuse(409, "request", "export_not_this_kind",
                      f"run {row.get('id')} is no address map (sass_trace with address_map: true makes one)")
    if export == "addresses" and (doc.get("reads") or {}).get("mode") != READS_ADDRESS:
        return refuse(409, "request", "export_not_this_kind",
                      f"run {row.get('id')} is no address log (sass_trace with address_log: true makes one)")
    return None


def _export(row: dict, doc: dict, decoded, export: str, t_op: float, *, keep=None, warp=None,
            lanes=None) -> Tuple[int, dict]:
    """A stored run's whole-capture CSV (EXPORTS), the same text the CLI writes beside the document, for a run
    of the kind :func:`_export_refusal` passed. An address log's lines are cut as its pages are: by the rows
    and opcodes ``keep`` holds, one ``warp`` and ``lanes``."""
    base = {"run_id": row.get("id"), "export": export}
    if export == "map":
        return 200, {"ok": True, "stage": "sass_trace-export", **base, "csv": _addrmap.to_csv(doc["addrmap"]),
                     "elapsed_ms": _ms(t_op)}
    log = _page.addresses_csv(decoded, doc, keep=keep, warp=warp, lanes=lanes)
    return 200, {"ok": True, "stage": "sass_trace-export", **base, **log, "elapsed_ms": _ms(t_op)}


def _op_sass_trace_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A STORED sasstrace run: ``{run_id}`` -> that run, ``{name}`` -> the
    newest for the artifact (narrowed by ``function`` / ``patch_id``).
    ``warp``, ``lanes``, ``offset``, ``limit`` pick the page of records;
    ``list_only`` returns the run list.  Hermetic."""
    t_op = time.monotonic()
    run_id, name, function, patch_id = (body.get("run_id"), body.get("name"),
                                        body.get("function"), body.get("patch_id"))
    if run_id is not None and (not isinstance(run_id, str) or not run_id.startswith("rn_")):
        return req400("'run_id' must be a run id (rn_…)")
    if run_id is None and not isinstance(name, str):
        return req400("pass 'run_id' (a stored sasstrace run) or 'name' (the artifact "
                       "whose newest trace you want)")
    if name is not None and not isinstance(name, str):
        # every named field filters, so a mistyped one must not be dropped
        return req400("'name' must be the artifact's name (a string), or absent")
    if patch_id is not None and (isinstance(patch_id, bool) or not isinstance(patch_id, int)
                                 or patch_id < 0):
        return req400("'patch_id' must be a recorded patch id (int), 0 for the "
                       "original cubin, or absent for any")
    err = _unknown_keys(body, _SASS_TRACE_GET_KEYS, "sass_trace_get")
    if err is not None:
        return err
    list_only = body.get("list_only", False)
    if not isinstance(list_only, bool):
        return req400("'list_only' must be true or false")
    export = body.get("export")
    if export is not None and export not in EXPORTS:
        return req400(f"'export' must be one of {', '.join(EXPORTS)}: addresses (an address log's every "
                      "address, §3f) or map (an address map's ranges, §3e), each as CSV")
    document = body.get("document")
    if document is not None and not isinstance(document, bool):
        return req400("'document' must be true or false (default: the document and the run "
                       "list ride the first page only)")
    warp = body.get("warp")
    if warp is not None and (isinstance(warp, bool) or not isinstance(warp, int) or warp < 0):
        return req400("'warp' must be a global warp index (int) or absent")
    lanes = body.get("lanes")
    if lanes is not None:
        if (not isinstance(lanes, list)
                or any(isinstance(l, bool) or not isinstance(l, int) or not 0 <= l < LANES
                       for l in lanes)):
            return req400(f"'lanes' must be a list of lane indices 0..{LANES - 1}", "bad_lanes")
    offset = body.get("offset", 0)
    limit = body.get("limit", PAGE_DEFAULT)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return req400("'offset' must be an int >= 0")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= PAGE_MAX:
        return req400(f"'limit' must be an int 0..{PAGE_MAX}")
    page_opts, perr = _page_options(body)
    if perr is not None:
        return perr
    runs = load_runs(cfg, name if isinstance(name, str) else None)
    rows = _sasstrace_rows(cfg, name if isinstance(name, str) else None, function,
                           patch_id, runs)
    failed = (_failed_attempts(cfg, name, function, patch_id)
              if run_id is None and isinstance(name, str) else [])
    if list_only:
        out = {"ok": True, "stage": "sass_trace-list", "name": name,
               "elapsed_ms": _ms(t_op),
               "runs": _run_listing([r for r in rows
                                     if run_id is None or r.get("id") == run_id], cfg)}
        if failed:
            # failures before anything was stored: an empty `runs` is not the whole story
            out["failed"] = failed
        return 200, out
    row = next((r for r in rows if run_id is None or r.get("id") == run_id), None)
    gone = []
    if run_id is None:
        # The newest run whose document and records are still on this serve;
        # newer ones whose files are gone are skipped and named.
        here = [r for r in rows if r.get("sasstrace_file") and all(
            _kept(cfg, r[k]) for k in ("sasstrace_file", "records_file") if r.get(k))]
        gone = [r.get("id") for r in rows[:rows.index(here[0])]] if here \
            else [r.get("id") for r in rows]
        row = here[0] if here else None
        if row is None and rows:
            return 404, {"ok": False, "stage": "request", "code": "trace_missing",
                         "error": f"the stored SASS traces of {name!r}"
                                  + (f" function {function!r}" if function else "")
                                  + f" ({len(rows)}) have no files on this serve",
                         "hint": "sass_trace {name, function} records one; "
                                 "sass_trace_get {name, list_only: true} lists the runs"}
    if row is None:
        have = sorted({r.get("function") for r in _sasstrace_rows(cfg, name, None, None, runs)
                       if r.get("function")}) if isinstance(name, str) else []
        why = (f"no stored sasstrace run {run_id!r}" if run_id else
               f"no SASS trace has been stored for artifact {name!r}"
               + (f" function {function!r}" if function else "")
               + " yet — run /api/sass_trace once"
               + (f". Stored kernels: {have}" if have else ""))
        out = {"ok": False, "stage": "request", "code": "no_stored_trace", "error": why}
        if failed:
            out["error"] += (f". The last attempt failed: {failed[0]['verdict']}"
                             if len(failed) == 1 else
                             f". {len(failed)} attempts failed; the last: "
                             f"{failed[0]['verdict']}")
            out["failed"] = failed
        return 404, out
    try:
        with open(captures.payload_path(cfg.data_dir, row["sasstrace_file"])) as f:
            doc = json.load(f)
        refusal = _export_refusal(row, doc, export) if export is not None else None
        if refusal is not None:
            return refusal
        decoded = _load_decoded(cfg, row, doc)
    except (OSError, ValueError, SasstraceError) as e:
        return 500, {"ok": False, "stage": "sass_trace-get",
                     "error": f"stored sasstrace unreadable: {e}"}
    if export == "map":
        return _export(row, doc, decoded, export, t_op)
    traced = [w.warp for w in decoded.warps]
    if export is not None and (warp is None or warp in traced):
        dests, rows_cut, ops = page_opts["keep"]
        keep = _page.record_filter(doc, dests=dests, rows=rows_cut, ops=ops)
        return _export(row, doc, decoded, export, t_op, keep=keep, warp=warp, lanes=lanes)
    if warp is not None and warp not in traced:
        # an empty page would read as a warp that wrote nothing
        return refuse(404, "request", "warp_not_traced",
                      f"warp {warp} was not traced by run {row.get('id')}: it traced "
                      + (traced_words(traced) if traced else "no warp"),
                      detail={"traced": traced})
    paged = _page_of(decoded, warp, lanes, offset, limit, page_opts, doc)
    filtered = any(body.get(k) is not None
                   for k in ("warp", "lanes", "dest", "opcode", "rows"))
    reply = {"ok": True, "stage": "sass_trace-get", "name": row.get("artifact"),
             "function": row.get("function"), "run_id": row.get("id"),
             **_lost_of(decoded, doc),
             "patch_id": row.get("patch_id"), "stack_version": row.get("stack_version"),
             **{k: row[k] for k in MEASURED_KEYS if k in row},
             "gpu_type": row.get("gpu_type"), "launch": row.get("launch"),
             "execution": doc.get("run_provenance") or {},
             **({"launch_plan_mismatch": row["launch_plan_mismatch"]} if row.get("launch_plan_mismatch") else {}),
             "created_at": row.get("created_at"), "elapsed_ms": _ms(t_op),
             "sasstrace_file": row.get("sasstrace_file"), "records_file": row.get("records_file"),
             **({"seeded": row["seeded"]} if row.get("seeded") else {}),
             **({"untraced": doc["untraced"]} if doc.get("untraced") else {}),
             **paged}
    # The document and run list ride the first page only unless asked;
    # document: false sends it without its per-instruction tables.
    if gone:
        reply["skipped_runs"] = {"ids": gone[:8],
                                 "why": "newer runs whose files are not on this serve"}
    if filtered and not document:
        # a filtered page is the answer; the document is not asked for
        if isinstance(doc.get("summary"), dict):
            reply["summary"] = doc["summary"]
        if offset == 0:
            reply["document_note"] = ("a filtered page leaves the run's document "
                                      "out; document: true sends it")
    elif document or (document is None and offset == 0):
        reply["sasstrace"] = doc
        reply["runs"] = _run_listing(_sasstrace_rows(cfg, row.get("artifact"), None, None, runs), cfg)
    elif document is False and offset == 0:
        reply["sasstrace"] = _slim_document(doc)
    return 200, reply

"""The block-scoped value trace (docs/INLINE_SASS.md §15): the patched SASS twin and the ``else``
reference twin, run on one GPU with the same inputs, record each block's inputs and outputs and diff.

Both sides come from one ``TracePlan``, so sub_ids align exactly with no matching heuristic. The probe
buffer is a static table (lis_probe.cuh): a header, a fired counter per (point, thread), then 16-byte
slots. A static slot costs one store and no load; a load per probe is a scoreboard dependency, and with one
the scheduler of record placed 6 of 15 demo kernels, without it 14. So ``iters=1`` keeps the last firing
and the counter still reports how many there were. The probes change the schedule: this answers "which
value", never "how fast".
"""
from __future__ import annotations

import os
import contextvars
import functools
import json
import re
import threading
import struct
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from rsi_core.mathmode import with_default_math

from .. import trace_scan
from ..source_text import SourceNotUtf8, utf8_text
from ..nvtools import clip_stderr as _clip_stderr
from .errors import InlineSassError
from .syntax import line_span
from .tracepoints import PROBE_FN, TracePlan, build_plan

__all__ = ["run_block_trace", "BLOCK_ATTACH_SRC", "block_wire", "layout",
           "slots_to_records", "exit_points", "exited_lanes", "exit_aside", "TRACE_SCHEMA",
           "DEFAULT_ITERS"]

TRACE_SCHEMA = "lineinfo-split/blocktrace@1"

# Appended after the last line of both twins, so no manifest line moves. Same name and signature as
# mcp_trace._ATTACH_SRC, so the run item needs no special case.
BLOCK_ATTACH_SRC = """
// Block-trace attach (inline_sass/blocktrace.py). `warp_sel` is accepted
// and ignored: the block probe gates on a COMPILE-TIME tid range
// (-DLIS_TID_LO / -DLIS_STRIDE), because a device global would cost a load
// inside every probe and a patched kernel has no scoreboard to spare.
extern "C" __global__ void __lis_kbox_attach(void *p, int warp_sel) {
    __lis_slots = p;
    ((unsigned int *)p)[0] = (unsigned int)LIS_TOTAL_SLOTS;
    ((unsigned int *)p)[1] = 0u;
    (void)warp_sel;
}
"""

SLOT_BYTES = 16
DEFAULT_ITERS = 1
MAX_SLOTS = 1 << 22


def layout(points: int, stride: int, iters: int, parts: int = 1) -> Dict[str, int]:
    """Byte offsets of the probe buffer, mirroring lis_probe.cuh: ``parts`` slots per (point,
    iteration, thread), one per 8-byte part of the widest value (LIS_PARTS)."""
    points = max(1, int(points))
    stride = max(1, int(stride))
    iters = max(1, int(iters))
    parts = max(1, int(parts))
    fired_bytes = ((4 * points * stride + 15) // 16) * 16
    return {
        "points": points, "stride": stride, "iters": iters, "parts": parts,
        "header": 16, "fired_off": 16, "fired_bytes": fired_bytes,
        "rec_off": 16 + fired_bytes,
        "rec_slots": points * iters * parts * stride,
        "total_slots": fired_bytes // 16 + points * iters * parts * stride,
    }


_WIDE = re.compile(r"LIS_WIDE_VALUE LIS_PARTS=(\d+)")
# bytes of the scalars a CUDA vector type is made of (char4, uint2, double2, half2, ...)
_ELEM_BYTES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "float": 4, "long": 8,
               "ulong": 8, "longlong": 8, "ulonglong": 8, "double": 8, "half": 2, "__half": 2, "bfloat16": 2,
               "__nv_bfloat16": 2}
# CUDA 13's 32-byte vectors also come aligned to 16 or 32 (double4_16a, long4_32a)
_VECTOR = re.compile(r"(?:struct\s+)?(\w+?)([1-4])(?:_(?:16|32)a)?$")


def _dtype_parts(dtype: str) -> int:
    """The slots per value (LIS_PARTS: 1, 2 or 4) an operation's CUDA vector type takes, as lis_probe.cuh counts
    them; 1 for a scalar, a pointer or a type the split does not name, whose width the build learns (_wider)."""
    t = re.sub(r"\b(const|volatile|__restrict__)\b", "", str(dtype or "")).strip()
    if re.fullmatch(r"(?:struct\s+)?dim3", t):
        return 2                        # three 4-byte words
    m = _VECTOR.fullmatch(t) if "*" not in t else None
    if not m or m.group(1) not in _ELEM_BYTES:
        return 1
    return _bytes_parts(_ELEM_BYTES[m.group(1)] * int(m.group(2)))


def _bytes_parts(nbytes: int) -> int:
    words = (int(nbytes) + 7) // 8
    return 1 if words <= 1 else 2 if words == 2 else 4


def table_parts(plan: TracePlan, op_rows=()) -> int:
    """The slots per value the table starts with: the widest asserted binder (``in_128(x)``) and operation
    vector type. A binder with no width suffix whose value is wider than 8 bytes widens it at the build."""
    return max([_bytes_parts(p.width // 8) for p in plan.points if p.width]
               + [_dtype_parts(r.get("dtype")) for r in op_rows] + [1])


def _wider(err, parts: int) -> Optional[int]:
    """The slots per value a twin's refused compile asks for (lis_probe.cuh's LIS_WIDE_VALUE
    static_assert), when more than ``parts``; else None."""
    if not err:
        return None
    need = max((int(x) for x in _WIDE.findall(json.dumps(err, default=str))), default=0)
    return need if need > parts else None


class ExitPoints(NamedTuple):
    """A traced block whose SASS body holds an EXIT: its first in-point counts the lanes that entered it
    and its first out-point the lanes that came out (tracepoints._exit_marks gives every such block both)."""
    block: int
    line: int
    first_in: int
    first_out: int


def exit_points(plan: TracePlan) -> List[ExitPoints]:
    return [ExitPoints(b, line, plan.block_in[b][0].id, plan.block_out[b][0].id)
            for b, line in sorted(plan.exits.items())]


def exited_lanes(fired, exits: Sequence[ExitPoints], tid_lo: int,
                 block_threads: int = 0) -> Tuple[List[Dict[str, Any]], int]:
    """The lanes that EXITed inside a block, and how many lanes entered a block more than once without
    coming out. A lane that EXITs enters once more than it comes out and fires nothing after, so at most
    one block says so; any other gap is no EXIT this rule can name. A capture that did not complete
    cannot tell an exited lane from a stuck one, and the caller asks this only of a complete one."""
    import numpy as np
    out, odd = [], 0
    for e in exits:
        entered = fired[e.first_in].astype(np.int64)
        came_out = fired[e.first_out].astype(np.int64)
        odd += int((entered - came_out > 1).sum())
        for s in np.flatnonzero(entered - came_out == 1).tolist():
            tid = int(tid_lo) + int(s)
            # the record's warp and lane, as slots_to_records and trace._parse_blob find them
            if block_threads and block_threads % 32:
                blk, inblk = divmod(tid, int(block_threads))
                warp, lane = blk * ((int(block_threads) + 31) // 32) + (inblk >> 5), inblk & 31
            else:
                warp, lane = tid >> 5, tid & 31
            out.append({"tid": tid, "warp": warp, "lane": lane, "block": int(e.block),
                        "line": int(e.line), "first_in": int(e.first_in),
                        "entered": int(entered[s]), "came_out": int(came_out[s])})
    return sorted(out, key=lambda x: x["tid"]), odd


def exit_aside(exited: List[Dict[str, Any]], sass_fired, ref_fired, tid_lo: int, iters: int) -> set:
    """The (tid, sub_id) pairs of exited lanes whose kept values are of different firings in a block
    trace's two sides, for that trace's own diff (trace.diff_traces ``aside``). Kept from the first firing
    on (iters > 1), firing k pairs with firing k, so none; kept as the last firing (iters 1), a point the
    exited lane fired a different number of times than the reference did (both at least once) keeps another
    firing's value."""
    if iters > 1 or ref_fired is None or sass_fired is None:
        return set()
    out = set()
    for e in exited:
        s = e["tid"] - int(tid_lo)
        cs, cr = sass_fired[:, s], ref_fired[:, s]
        # a point only one side fired has no counterpart, a difference to report rather than hold back
        out |= {(e["tid"], p) for p in range(len(cs)) if 0 < int(cs[p]) and 0 < int(cr[p]) and cs[p] != cr[p]}
    return out


def slots_to_records(body: bytes, n: int, lay: Dict[str, int],
                     tid_lo: int, block_threads: int = 0,
                     exits: Sequence[ExitPoints] = (),
                     fired_box: Optional[Dict[str, Any]] = None
                     ) -> Tuple[bytes, Dict[str, Any]]:
    """The static table -> the ``[u32 n][n * LisRecord]`` blob trace post-processing reads, and a firing
    report. ``exits`` adds the report's ``exited`` lanes (:func:`exited_lanes`); ``fired_box`` receives
    the fired counters, for the other side's :func:`exit_aside`.

    A static table has no sequence counter, so records order by (warp, clock, point, iteration, lane):
    clocks are per SM, so warp leads, and every lane of one firing reads the same clock, so a firing stays
    contiguous. ``block_threads`` finds physical warps as ``trace._parse_blob`` does: a 48-thread block
    owns two warps, so ``tid >> 5`` would merge one block's tail with the next block's head."""
    import numpy as np

    from ..trace import _PART_BIT, _REC_DT

    P, S, I, W = lay["points"], lay["stride"], lay["iters"], lay.get("parts", 1)
    fired_bytes = lay["fired_bytes"]
    slot = np.dtype([("clk", "<u4"), ("meta", "<u4"), ("bits", "<u8")])
    have = min(int(n) * SLOT_BYTES, len(body))
    if have < fired_bytes + lay["rec_slots"] * SLOT_BYTES:
        return struct.pack("<I", 0), {
            "error": "the probe buffer came back short "
                     f"({have} of {fired_bytes + lay['rec_slots'] * SLOT_BYTES}"
                     " bytes)"}
    fired = np.frombuffer(body, dtype="<u4", count=P * S, offset=0).reshape(P, S)
    recs = np.frombuffer(body, dtype=slot, count=P * I * W * S,
                         offset=fired_bytes).reshape(P, I, W, S)
    kept = np.minimum(fired, I)
    pi, ii, si = np.nonzero(np.arange(I).reshape(1, I, 1) < kept[:, None, :])
    # a value of k 8-byte parts fills slots 0..k-1, and its first slot's word says k
    # (lis_probe.cuh __lis_word; a bare scalar's says 0): one record per part, in order
    k = np.clip((recs["meta"][pi, ii, 0, si] >> np.uint32(24)) & np.uint32(0x7F), 1, W).astype(np.int64)
    kp = np.ones(P, dtype=np.int64)            # a point's parts: one type, so one k
    kp[pi] = k
    if W > 1:
        # a firing writes its clock and word into every part: parts that disagree (a live read
        # caught between two firings' stores, or a part never written) were no one value
        c, m = recs["clk"][pi, ii, :, si], recs["meta"][pi, ii, :, si]
        j = np.arange(W, dtype=np.uint32)
        same = ((c == c[:, :1]) & ((m & ~_PART_BIT) == (m[:, :1] & ~_PART_BIT))
                & (((m & _PART_BIT) >> np.uint32(16)) == j))
        whole = (same | (j >= k[:, None])).all(axis=1)
        pi, ii, si, k = pi[whole], ii[whole], si[whole], k[whole]
    g = np.repeat(np.arange(len(pi)), k)
    jj = np.arange(len(g)) - np.repeat(np.cumsum(k) - k, k)
    pi, ii, si = pi[g], ii[g], si[g]
    n_rec = len(pi)
    out = np.empty(n_rec, dtype=_REC_DT)
    tid = (np.uint32(tid_lo) + si.astype(np.uint32))
    clk = recs["clk"][pi, ii, 0, si]
    out["tid"] = tid
    out["sub_id"] = pi.astype(np.int32)
    out["type"] = recs["meta"][pi, ii, jj, si].view(np.int32)
    out["bits"] = recs["bits"][pi, ii, jj, si]
    if block_threads and block_threads % 32:
        bt = np.uint32(block_threads)
        wpb = np.uint32((block_threads + 31) // 32)
        blk = tid // bt
        warp = blk * wpb + ((tid - blk * bt) >> np.uint32(5))
    else:
        warp = tid >> np.uint32(5)
    key = _unwrapped(clk, warp)
    order = np.lexsort((jj, si, ii, pi, key, warp))
    out = out[order]
    out["seq"] = np.arange(n_rec, dtype=np.uint32)
    report = {
        "fired_max": int(fired.max()) if fired.size else 0,
        "fired_total": int(fired.sum()),
        # the records every firing made, a point's k slots each time: `captured`'s unit
        "fired_records": int((fired.sum(axis=1, dtype=np.int64) * kp).sum()),
        "kept": int(kept.sum()),
        "truncated": [
            {"point": int(p), "fired": int(fired[p].max()), "kept": I}
            for p in range(P) if fired[p].max() > I],
    }
    if exits:
        report["exited"], odd = exited_lanes(fired, exits, tid_lo, block_threads)
        for e in report["exited"]:
            e["kept"] = I                       # the firings per point kept (trace._past_exit reads it)
        if odd:
            report["exited_unknown"] = (
                f"{odd} lane(s) entered a block that may EXIT more than once without coming out, which "
                "no single EXIT explains, so they are not read as exited")
    if fired_box is not None:
        fired_box["fired"] = fired.copy()
    return struct.pack("<I", n_rec) + out.tobytes(), report


def _unwrapped(clk, warp):
    """A per-warp sort key for ``clk`` that survives the 32-bit wrap (SR_CLOCKLO wraps every few seconds):
    within a warp the span is tiny, so the earliest sample follows the largest gap around the circle."""
    import numpy as np

    key = np.zeros(len(clk), dtype=np.uint32)
    for w in np.unique(warp):
        m = warp == w
        vals = np.unique(clk[m]).astype(np.int64)
        if len(vals) == 0:
            continue
        if len(vals) == 1:
            start = int(vals[0])
        else:
            gaps = np.diff(vals)
            # the gap that closes the circle, from the last back to the first
            wrap_gap = (int(vals[0]) + (1 << 32)) - int(vals[-1])
            start = (int(vals[0]) if wrap_gap >= int(gaps.max()) else int(vals[int(np.argmax(gaps)) + 1]))
        key[m] = ((clk[m].astype(np.int64) - start) % (1 << 32)).astype(np.uint32)
    return key


def block_wire(lay: Dict[str, int], tid_lo: int, report: Dict[str, Any],
               block_threads: int = 0, exits: Sequence[ExitPoints] = (),
               fired_box: Optional[Dict[str, Any]] = None):
    """The block trace's :class:`mcp_trace.ProbeWire`; ``report`` is filled when the buffer is decoded."""
    from ..mcp_trace import ProbeWire

    wire = None

    def to_blob(body: bytes, n: int) -> bytes:
        blob, rep = slots_to_records(body, n, lay, tid_lo, block_threads, exits, fired_box)
        report.update(rep)
        # the header holds the slot count, not a running total: report the records the kernel's
        # firings made, in the unit `captured` counts (a slot per 8-byte part of a value)
        wire.total_seen = rep.get("fired_records", 0)
        return blob

    wire = ProbeWire(BLOCK_ATTACH_SRC, SLOT_BYTES, to_blob=to_blob, name="lis_slot@1", whole=True)
    return wire


def probe_flags(ctx: Dict[str, Any]) -> List[str]:
    from .. import trace as trace_mod
    lay = ctx["layout"]
    header = os.path.join(trace_mod._RUNTIME, "lis_probe.cuh")
    return [
        # -include, not a prepended #include: the SASS twin's manifest names lines
        "-include", header, "-I", trace_mod._RUNTIME,
        f"-DLIS_POINTS={lay['points']}u",
        f"-DLIS_STRIDE={lay['stride']}u",
        f"-DLIS_ITERS={lay['iters']}u",
        f"-DLIS_PARTS={lay.get('parts', 1)}u",
        f"-DLIS_TID_LO={int(ctx['tid_lo'])}u",
        f"-DLIS_TID_MODE={int(ctx['tid_mode'])}",
        f"-DLIS_GATE={1 if ctx['gate'] else 0}",
    ]


def _scanned(ctx: Dict[str, Any], box: Optional[Dict[str, Any]] = None):
    """The value trace's own compile seam (``trace_scan._compile_scanned``) for both twins: only the
    server's safe flags, no injected toolchain env, and only what the ``.cpp1.ii`` scan passed. The trace's
    ``extra`` flags lead the caller's, then ``ctx['includes']``. A refusal, stamped ``stage: compile``, is
    also kept in ``box['refusal']``. Every compile is then held to the headers it read
    (``_headers_read_refusal``, with ``ctx['project_dir']`` and ``ctx['copies']``): one that succeeded
    and read a header of the person's that is not UTF-8 refuses, so nothing it built is used, and one
    that failed refuses for such a header in place of its own error, from the text it kept."""
    user = list(ctx.get("nvcc_flags") or [])
    inc = _search_flags(ctx)

    def compile(src_path, out, *, extra, own_marker_offsets=None, **kw):
        lead = list(extra or []) + inc
        seen = kw.pop("seen", None)
        seen = {} if seen is None else seen
        # a header changed after this has changed while the compile may have read it
        since = time.time_ns() - _CLOCK_TICK_NS
        cp, bad = trace_scan._compile_scanned(
            src_path, out, lead=lead, extra=[], nvcc_flags=user,
            own_marker_offsets=own_marker_offsets, seen=seen, **kw)
        if bad is not None:
            bad = dict(bad, stage="compile")
        elif ctx.get("project_dir"):
            ok = cp.returncode == 0
            got = _headers_read_refusal(src_path, seen.get("texts" if ok else "failed_texts") or [],
                                        lead + user, ctx["project_dir"], ctx.get("copies"), since)
            # a compile that failed said nothing of what it read when it kept no text: its error stands
            bad = got if ok or (got is not None and got.get("stage") == "source") else None
        if bad is not None and box is not None:
            box["refusal"] = bad
        return cp, bad
    return compile


# how far a file's status time may lag the clock that dated the compile's start: the kernel stamps a
# file with its coarse clock, at most one tick (1 to 10 ms) behind
_CLOCK_TICK_NS = 20_000_000


def _search_flags(ctx: Dict[str, Any]) -> List[str]:
    """The trace's own header-search directories and the build's define tokens, which lead the caller's
    flags in both twins' compile (after the probe flags)."""
    return ([a for d in (ctx.get("includes") or ()) for a in ("-I", d)]
            + ["-D" + t for t in ctx.get("defines") or ()])


def _headers_read_refusal(src_path: str, texts: List[bytes], flags: List[str], project_dir: str,
                          copies: Optional[Dict[str, str]] = None,
                          since_ns: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A refusal for a twin's compile from the preprocessed texts its device compiler was given
    (``texts``, each a ``.cpp1.ii`` nvcc kept), else None. The check reads what this
    compile read, with its own text, defines (``LIS_PARTS`` of a rebuild too), flags and target arch,
    so it holds for the first build and for every rebuild, whether or not operation probes are on.

    Each file the texts' line markers say was included from under the person's ``project_dir`` that is
    not UTF-8 is refused with ``source_not_utf8`` (stage ``source``, with ``file``, ``line``, ``offset``
    and the hint), unless the compile found it only through a header-search directory inside the
    project, such as ``-I third_party/lib``: the trace only reads that file through nvcc and never
    rewrites or stores it (source_text.refuse_files_under has the rule, include_origin how an
    inclusion is told apart). A directive's name is read from its includer at the line the marker
    gives, mapped back through the includer's own ``#line`` directives; a name that cannot be read
    (``#include MACRO``) is resolved by running the search again (include_origin.found_in).
    ``copies`` maps a private copy of a directory (a trace's ``source_tree.*``, or its copy of a tree)
    to the directory it copies, so a file read from a copy of the project is the project's. A file of
    the person's whose status changed since ``since_ns``, when the compile started, refuses as
    ``source_changed``, since the bytes checked may not be the bytes the compiler read. A text whose
    markers never name the compiled file says nothing of what it read, so it refuses by name
    (``headers_unchecked``) rather than pass unchecked."""
    from ..include_origin import Inclusion, header_search_dirs, name_at_line, physical_line
    from ..source_text import ChangedDuringBuild, refuse_files_under
    real_dir = functools.lru_cache(maxsize=None)(os.path.realpath)

    @functools.lru_cache(maxsize=None)
    def real(path: str) -> str:
        """``os.path.realpath(path)``, its directory resolved once for all its files (cub's headers are
        1300 files in a few dozen directories)."""
        if os.path.islink(path):
            return os.path.realpath(path)
        head, tail = os.path.split(path)
        return os.path.join(real_dir(head or "."), tail)
    pairs = sorted(((real(c), real(o)) for c, o in (copies or {}).items()), key=lambda p: -len(p[0]))

    def canon(path: str) -> str:
        """The real path ``path`` stands for: a path in a copy, mapped to the directory it copies."""
        for copy, orig in pairs:
            if path == copy or path.startswith(copy + os.sep):
                return orig + path[len(copy):]
        return path
    root = canon(real(project_dir))
    main = real(src_path)
    named, found = set(), []
    for text in texts:
        files, incs = trace_scan.read_files(text)
        named.update(files)
        found += incs
    if src_path not in named and main not in {real(f) for f in named}:
        return {"error": "headers_unchecked", "stage": "compile", "code": "headers_unchecked",
                "reason": (f"the block trace's compile of {os.path.basename(src_path)} left no "
                           "preprocessed text that names it, so which headers it read is unknown and "
                           "a header of yours that is not UTF-8 could not be refused; nothing it built "
                           "is used")}
    lines: Dict[str, List[bytes]] = {}

    def inclusion(row) -> Inclusion:
        """``row``'s inclusion, its directive read from the includer's own lines."""
        if row.includer is None:
            return Inclusion(row.path, None)
        path = real(row.includer)
        if path not in lines:
            try:
                with open(path, "rb") as fh:
                    lines[path] = fh.read().split(b"\n")
            except OSError:
                lines[path] = []
        got = lines[path]
        at = physical_line(got, row.line, row.renames) if row.line is not None else None
        name, quoted = name_at_line(got, at) if at is not None else (None, None)
        return Inclusion(row.path, row.includer, name, quoted)
    prefix = root.rstrip(os.sep) + os.sep
    try:
        # only the project's files need the directive's name, which reads their includer
        refuse_files_under(root, (inclusion(row) for row in found if canon(real(row.path)).startswith(prefix)),
                           search_dirs=header_search_dirs(trace_scan._header_search_values(flags)),
                           skip=(main,), canon=canon, since_ns=since_ns)
    except (SourceNotUtf8, ChangedDuringBuild) as e:
        return {"error": e.code, "stage": "source", "reason": str(e), **e.reply_fields()}
    return None


# Scoreboard scopes the SASS twin tries in order: a traced build adds instructions around the block, so
# when minimal-pin cannot place them it retries at program scope, and then lets the scheduler re-stall the
# compiler's rows too, because the probes may find no room beside ptxas's own stalls (lesson 05-06's
# playground). A value trace reads values, not timing, so re-stalled compiler rows cost it nothing.
SB_LADDER = ("block", "program", "program+stalls")


def twin_refusal(res: Any, copies: Any) -> Optional[str]:
    """Why a SASS twin built in exact for the author's exact apply may not ship, else None. Exact
    checks no floor, so the twin's build lists every pair below its floor in the words it shipped
    (patch.FLOOR_SURFACE). A pair may stay there only when the author's own spanned rows in one copy of one
    block time it ("yours"), the twin bound that copy row for row as the apply did (``copies``, the apply's
    instance reports), and in both builds the pair's rows shipped as pinned (``_gap_as_pinned``), so the author's
    own build runs the same pair at the same spacing. The twin binds its blocks again, under the probes' register
    pressure, and the patch round may raise a pinned stall at a junction the probes change, so a copy bound or
    shipped otherwise may hold a pair the author's build does not. Any other pair, a probe's or a compiler row's or
    one a row left to the scheduler times, refuses, and so does a check that did not run, as the default preset
    refuses them."""
    surface = (getattr(res, "sched", None) or {}).get("floor_surface")
    if not isinstance(surface, dict) or not surface:
        return ("the floor check of the traced twin did not run, so nothing shows which of its pairs ship "
                "below a floor")
    twin = {_copy_key(i): i for i in (getattr(res, "instances", None) or ()) if isinstance(i, dict)}
    applied = {_copy_key(i): i for i in (copies or ()) if isinstance(i, dict)}
    for fn, got in sorted(surface.items()):
        if got.get("error"):
            return f"the floor check of the traced twin could not run for {fn}: {got['error']}"
        for rec in got.get("records") or ():
            pair = ("a %s pair on %s at %s below its floor of %s (its rows %s and %s, from 1)"
                    % (rec.get("kind"), rec.get("reg"), rec.get("spacing"), rec.get("floor"),
                       _from_1(rec.get("producer")), _from_1(rec.get("consumer"))))
            if rec.get("owner") != "yours":
                return (f"the traced twin ships {pair}, which a probe, a compiler row or a row left to the "
                        "scheduler times: in an exact twin only a spacing your own pinned rows in one copy of a "
                        "block set may stay below a floor")
            key = (fn, rec.get("block"), rec.get("instance"))
            mine, theirs = twin.get(key), applied.get(key)
            where = f"in copy {rec.get('instance')} of block {rec.get('block')}"
            if mine is None or theirs is None or _bound_rows(mine) != _bound_rows(theirs):
                return (f"the traced twin ships {pair} {where}, which it bound otherwise than your apply did (the "
                        "probes' register pressure), so the pair may be one your own build does not run")
            rows = rec.get("rows") or {}
            if not (_gap_as_pinned(mine, rows) and _gap_as_pinned(theirs, rows)):
                return (f"the traced twin ships {pair} {where}, where a pin of the pair did not ship as written in "
                        "the twin or in your apply (or no check said), so its spacing may not be your build's")
    return None


def _copy_key(report: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    return report.get("function"), report.get("block"), report.get("index")


def _bound_rows(report: Dict[str, Any]) -> List[Tuple[Any, Any]]:
    """One block copy's rows as bound: each row's bound text and its pinned control (None: scheduled)."""
    return [(r.get("sass"), r.get("control")) for r in report.get("rows") or () if isinstance(r, dict)]


def _gap_as_pinned(report: Dict[str, Any], rows: Dict[str, Any]) -> bool:
    """One build shipped a pair's rows as pinned (``rows``: its producer, consumer and path, counted in the copy's
    bind rows): the build checked the copy's pins (its report's ``pins``, driver._shipped_pins), found each of the
    pair's rows, and changed none of them, save waits it added to the producer, which hold the producer back but
    leave the gap to the consumer as the pins set it."""
    pins = report.get("pins")
    producer = rows.get("producer")
    if not isinstance(pins, dict) or producer is None or rows.get("consumer") is None:
        return False
    pair = {producer, rows["consumer"], *(rows.get("path") or ())}
    if any(k in pair for k in pins.get("unplaced") or ()):
        return False
    return all(o.get("row") not in pair
               or (o.get("row") == producer and o.get("field") == "wait_mask" and not o.get("dropped"))
               for o in pins.get("overridden") or ())


def _from_1(row: Any) -> Any:
    return row + 1 if isinstance(row, int) else row


def build_sass_side(src: bytes, plan: TracePlan, ctx: Dict[str, Any], *,
                    file_label: str, workdir: str,
                    sb_scope: Optional[str] = None,
                    counter_base: int = 0,
                    source_dir: Optional[str] = None,
                    functions: Optional[List[str]] = None,
                    mode: Optional[str] = None, mode_level: Any = None,
                    sass_values: Optional[Dict[Any, Any]] = None,
                    own_apply: Optional[Dict[str, Any]] = None) -> Tuple[Any, Any]:
    """Patch the SASS twin, probes and all -> ``(cubin, meta)``, ``(None, InlineSassResult)`` on a patch
    refusal, or ``(None, dict)`` when the compile seam refused. ``functions``: patch only these (the
    traced kernel), so another kernel's block cannot refuse the build; a C++ kernel's plain name is
    resolved to its one mangled symbol once the twin is compiled. ``mode`` and ``mode_level``: the
    preset and its level, as the serve resolved them (None: ``KG_SCHED_DEFAULT``, then the default).
    ``sass_values``: the defines each kernel's ``#NAME`` rows read, as ``driver.match_and_patch`` takes them.
    ``own_apply``: ``{"exact": True, "unverified_schedule": its label or None, "copies": its instance reports
    of the traced kernel}`` when the author's exact apply asks for an exact twin first (the reported case,
    serve/blocktrace_ops.own_apply). Built in exact at ``sb_scope`` or the block scope, that twin ships only as
    ``twin_refusal`` allows, and its meta carries the apply's label (else the twin's own), so a traced exact
    build reads as unverified as the build itself. Refused, the twin builds in ``mode`` as it did before, and a
    refusal there names the exact twin's too."""
    import dataclasses
    from .modes import ModeLevel
    from .syntax import EXACT_SCHED_MODE

    side = dict(src=src, plan=plan, ctx=ctx, file_label=file_label, workdir=workdir, counter_base=counter_base,
                source_dir=source_dir, functions=functions, sass_values=sass_values)
    exact = None
    if (own_apply or {}).get("exact"):
        cub, meta = _build_rungs((sb_scope or "block",), EXACT_SCHED_MODE, ModeLevel("request"), own_apply,
                                 **side)
        # shipped, or the compile seam refused, which builds every rung alike
        if cub is not None or isinstance(meta, dict):
            return cub, meta
        exact = meta
    cub, meta = _build_rungs((sb_scope,) if sb_scope else SB_LADDER, mode, mode_level, None, **side)
    if cub is not None and exact is not None:
        # the trace runs the serve's preset, whose unpinned stalls may differ from the exact build's
        meta["exact_twin"] = {"code": exact.code, "reason": exact.reason}
    elif cub is None and exact is not None and not isinstance(meta, dict):
        meta = dataclasses.replace(
            meta, reason=f"{meta.reason} (the exact twin of your exact apply was refused first: {exact.reason})",
            detail=dict(meta.detail or {}, exact_twin={"code": exact.code, "reason": exact.reason}))
    return cub, meta


def _build_rungs(ladder: Tuple[str, ...], mode: Optional[str], mode_level: Any, own_apply: Optional[Dict[str, Any]],
                 *, src: bytes, plan: TracePlan, ctx: Dict[str, Any], file_label: str, workdir: str,
                 counter_base: int, source_dir: Optional[str], functions: Optional[List[str]],
                 sass_values: Optional[Dict[Any, Any]]) -> Tuple[Any, Any]:
    """build_sass_side's twin in ``mode``, one scoreboard scope of ``ladder`` after another until one ships; an
    exact twin (``own_apply``) in its own work folders, its floors surveyed (patch.FLOOR_SURFACE)."""
    import dataclasses
    from . import driver
    from .patch import FLOOR_SURFACE

    exact_twin = own_apply is not None
    scanned: Dict[str, Any] = {}
    sched = last = None
    for i, scope in enumerate(ladder):
        kw = dict(arch=ctx["target_arch"],
                  workdir=os.path.join(workdir, ("sass_exact_" if exact_twin else "sass_") + scope.replace("+", "_")),
                  file_label=file_label, sb_scope=scope, line_map=False,
                  report_mode_diff=False, extra=probe_flags(ctx),
                  counter_base=counter_base, append=ctx["attach_src"], trace=plan,
                  compile_scanned=_scanned(ctx, scanned), source_dir=source_dir,
                  mode=mode, mode_level=mode_level, sass_values=sass_values)
        surveyed = FLOOR_SURFACE.set(exact_twin)
        try:
            r = driver.compile_and_patch(src, functions=functions, **kw)
            mangled = _mangled_function(r, functions)
            if mangled is not None:
                functions[0] = mangled      # in place: the caller's next build starts from the symbol
                r = driver.compile_and_patch(src, functions=functions, **kw)
        finally:
            FLOOR_SURFACE.reset(surveyed)
        if scanned.get("refusal") is not None:
            return None, scanned["refusal"]
        why = twin_refusal(r, own_apply.get("copies")) if r.ok and exact_twin else None
        if why is not None:
            # a scheduling refusal, as the default preset's floor layer refuses the same pair
            r = dataclasses.replace(r, ok=False, code="REFUSED_SCHED", reason=why, detail={"sb_scope": scope})
        if r.ok:
            # the apply's label, else the twin's own (a block's own sched(exact) or force ships unchecked words too)
            label = ((own_apply.get("unverified_schedule") if exact_twin else None)
                     or getattr(r, "unverified_schedule", None))
            return r.cubin_b, {"sb_scope": scope, "sched": dict(r.sched),
                               "sha256": r.sha_b, "patched": True,
                               "instances": len(r.instances),
                               "escalated": i > 0,
                               **({"unverified_schedule": label} if label else {})}
        last = r
        if r.code != "REFUSED_SCHED":
            break
        sched = r
    if sched is not None and last.code != "REFUSED_SCHED":
        # A raw-word block refuses a wider rung for a non-scheduling reason; the last scheduling refusal
        # then says what stopped the build, and the retry rides along.
        return None, dataclasses.replace(
            sched,
            reason=(f"{sched.reason} (the sb_scope {scope!r} retry was "
                    f"refused too: {last.code}: {last.reason})"),
            detail=dict(sched.detail or {}, escalation={
                "sb_scope": scope, "code": last.code, "reason": last.reason}))
    return None, last


def _mangled_function(r, functions: Optional[List[str]]) -> Optional[str]:
    """The one mangled symbol of the plain kernel name a scoped patch refused as not in the cubin, as
    mcp_trace._cubin_kernel_symbol picks it; None when there is nothing to retry."""
    detail = getattr(r, "detail", None) or {}
    if getattr(r, "ok", True) or not functions or len(functions) != 1 \
            or detail.get("code") != "function_not_found":
        return None
    name = functions[0]
    present = (detail.get("detail") or {}).get("present") or []
    hits = [f for f in present if f.startswith(f"_Z{len(name)}{name}")]
    return hits[0] if len(hits) == 1 else None


def _beside(source_dir: Optional[str], name: str, again: bool = False) -> Optional[str]:
    """``name`` in the caller's directory beside the main, which must be free: the directory is a fresh
    copy of the main's tree, so a file there is one of the tree's (OSError names it). ``again``: a side
    building again (wider probe slots) replaces the twin its own first build wrote there."""
    if source_dir is None:
        return None
    path = os.path.join(source_dir, name)
    if again and os.path.isfile(path):
        os.unlink(path)
    if os.path.lexists(path):
        raise OSError(f"the tree holds a file {name!r} beside the main, where the block trace writes "
                      "a twin of it")
    return path


def build_plain_side(src: bytes, plan: TracePlan, ctx: Dict[str, Any], *,
                     which: str, file_label: str, workdir: str,
                     counter_base: int = 0,
                     source_dir: Optional[str] = None, again: bool = False) -> Tuple[Any, Any]:
    """Compile a twin that needs no patch: the reference (``which='ref'``) or the marker-free build of a
    source with no ``__sass__`` block (``which='plain'``). With ``source_dir`` it compiles beside the
    main, as the build did."""
    from .. import nvtools
    from .rewrite import rewrite_reference, rewrite_source

    if which == "ref":
        text = rewrite_reference(src, file_label=file_label, strict=True,
                                 counter_base=counter_base,
                                 trace=plan).reference
    else:
        text = rewrite_source(src, file_label=file_label, counter_base=counter_base, trace=plan).marked
    os.makedirs(workdir, exist_ok=True)
    base = os.path.basename(file_label) or "twin.cu"
    if not base.endswith(".cu"):
        base += ".cu"
    try:
        path = _beside(source_dir, f".{which}.{base}", again) or os.path.join(workdir, base)
    except OSError as e:
        return None, {"stage": "compile", "reason": str(e)}
    with open(path, "wb") as fh:
        fh.write(text)
        fh.write(b"\n" + ctx["attach_src"].encode("utf-8"))
    out = os.path.join(workdir, which + ".cubin")
    cp, bad = _scanned(ctx)(path, out, arch=ctx["target_arch"],
                            lineinfo=False, opt="-O3", extra=probe_flags(ctx))
    if bad is not None:
        return None, bad
    if cp.returncode != 0:
        return None, {"stage": "compile", "stderr": nvtools.clip_stderr(cp.stderr),
                      "reason": f"the block trace's {which} build does not "
                                "compile (host nvcc): "
                                f"{nvtools.compile_error_summary(cp.stderr)}"}
    with open(out, "rb") as fh:
        return fh.read(), {"patched": False}


def parse_twin(src: bytes, ref_ok: bool, *, file_label: str, workdir: str,
               counter_base: int = 0, source_dir: Optional[str] = None) -> str:
    """A file clang can read for the kernel's parameter types (``__sass__`` is not C++): the reference
    twin, else the untraced marker twin; beside the main with ``source_dir`` (OSError on a clash)."""
    from .rewrite import rewrite_reference, rewrite_source

    os.makedirs(workdir, exist_ok=True)
    path = (_beside(source_dir, ".parse." + (os.path.basename(file_label) or "twin.cu"))
            or os.path.join(workdir, "parse_twin.cu"))
    if ref_ok:
        text = rewrite_reference(src, file_label=file_label, strict=True, counter_base=counter_base).reference
    else:
        text = rewrite_source(src, file_label=file_label, counter_base=counter_base).marked
    with open(path, "wb") as fh:
        fh.write(text)
    return path


def tid_window(grid, block, warp: Optional[int]) -> Dict[str, Any]:
    """Which threads the capture keeps and the cheapest thread-id spelling for this launch. A warp number
    is resolved to its physical warp here, where the block geometry is known, not inside every probe."""
    bt = int(block[0]) * int(block[1]) * int(block[2])
    nthreads = bt * int(grid[0]) * int(grid[1]) * int(grid[2])
    if warp is None or int(warp) < 0:
        lo, stride = 0, max(1, nthreads)
    else:
        wpb = (bt + 31) // 32
        blk, inw = divmod(int(warp), wpb)
        lo = blk * bt + inw * 32
        stride = max(1, min(lo + 32, blk * bt + bt) - lo)
    one_block = int(grid[0]) * int(grid[1]) * int(grid[2]) == 1
    flat = int(block[1]) == 1 and int(block[2]) == 1 and int(grid[1]) == 1 and int(grid[2]) == 1
    mode = 2 if (one_block and flat) else (1 if flat else 0)
    return {"tid_lo": lo, "stride": stride, "tid_mode": mode,
            "gate": not (lo == 0 and stride >= nthreads),
            "nthreads": nthreads}


def _source_label(file_label) -> str:
    """The twins' file name: nvcc refuses a source without a .cu extension by the file's name, not the
    cause."""
    label = os.path.basename(str(file_label or "").replace("\\", "/")) or "kernel.cu"
    if os.path.splitext(label)[1].lower() not in (
            ".cu", ".cuh", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
        label += ".cu"
    return label


def _attribute_like(tok: str) -> bool:
    """A token before '(' that is not a function's name: ``__launch_bounds__(256)``, ``alignas(16)``,
    or a clause after the parameter list."""
    return (tok.startswith("__") and tok.endswith("__")) or tok in (
        "__declspec", "alignas", "decltype", "noexcept", "throw", "requires")


def _global_bodies(sc) -> List[Tuple[Tuple[str, ...], int, int]]:
    """``(names, '{' offset, '}' offset)`` of every ``__global__`` function definition the scanner walked
    past. ``names`` are every identifier in the header that opens a parenthesis, template arguments
    skipped: the kernel's name is one of them, but a macro before it (``LB(128) a(...)``) or after its
    parameter list (``a(...) TRAILING(x)``) reads the same, so a kernel's body is the one whose names
    hold it. A kernel a macro defines is not seen, so its blocks stay unassigned."""
    toks, at = sc._tok, sc._tok_at
    n = len(toks)

    def match(i: int, op: str, cl: str) -> int:
        depth = 0
        for k in range(i, n):
            depth += (toks[k] == op) - (toks[k] == cl)
            if depth == 0:
                return k
        return n

    def angle(i: int) -> int:
        """The '>' closing the template argument list at ``i``, with parentheses opaque; n if none."""
        depth = 0
        k = i
        while k < n and toks[k] not in ("{", ";"):
            if toks[k] == "(":
                k = match(k, "(", ")") + 1
                continue
            depth += (toks[k] == "<") - (toks[k] == ">")
            if depth == 0:
                return k
            k += 1
        return n

    out: List[Tuple[Tuple[str, ...], int, int]] = []
    i = 0
    while i < n:
        if toks[i] != "__global__":
            i += 1
            continue
        j, names, last = i + 1, [], None
        while j < n and toks[j] not in ("{", ";"):
            tok = toks[j]
            if tok == "<" and last is not None and toks[j - 1] == last:
                # k<sizeof(int)>: the parentheses are an argument, and a '<' or '>' inside them
                # (k<(N < 8)>) is a comparison
                close = angle(j)
                if close < n:
                    j = close + 1
                    continue
            if tok == "(":
                if last is not None and toks[j - 1] in (last, ">") and not _attribute_like(last):
                    names.append(last)
                j = match(j, "(", ")") + 1
                continue
            if re.fullmatch(r"[A-Za-z_]\w*", tok):
                last = tok
            j += 1
        if j >= n or toks[j] == ";" or not names:
            i = j + 1
            continue
        close = match(j, "{", "}")
        if close >= n:
            break
        out.append((tuple(names), at[j], at[close]))
        i = close + 1
    return out


class KernelBlocks(NamedTuple):
    own: List[int]                       # the block ids written in the kernel's own body
    others: Dict[int, str]               # {block id: the other kernel whose body holds it}
    other_spans: List[Tuple[int, int]]   # the other kernels' bodies, as byte ranges


def kernel_blocks(src: bytes, kernel: str, *, file_label: str, counter_base: int = 0
                  ) -> Optional[KernelBlocks]:
    """Where the file's blocks are written relative to ``kernel``, or None when the file has no
    ``__global__`` definition named ``kernel``. A block in a ``__device__`` helper is in neither list:
    only the build knows which kernels inline it."""
    from . import rewrite as _rw
    _text, sc, raw_blocks, _sites = _rw.scan_as_built(bytes(src).decode("latin-1"), file_label)
    bodies = _global_bodies(sc)
    if not any(kernel in names for names, _o, _c in bodies):
        return None
    own: List[int] = []
    others: Dict[int, str] = {}
    for idx, rb in enumerate(raw_blocks):
        home = next((names for names, o, c in bodies if o < rb.start < c), None)
        if home is None:
            continue
        if kernel in home:
            own.append(int(counter_base) + idx)
        else:
            # the name shown in refusals: the last one is the kernel's unless a macro trails it
            others[int(counter_base) + idx] = home[-1]
    return KernelBlocks(own, others, [(o, c) for names, o, c in bodies if kernel not in names])


def _plan_trace(src: bytes, *, file_label: str, counter_base: int, blocks, marks: bool,
                grid, block, warp, iters: int, held: Optional[KernelBlocks] = None,
                kernel: str = ""):
    """``(plan, window, layout)``, or the refusal dict when the selection names another kernel's block or its
    table could not come back. ``held``: the blocks and ``__trace__`` calls in another kernel's body are never
    planned. A plan with no point is no refusal here: the CUDA operations may add some (``_no_points``)."""
    others = held.others if held else {}
    if others:
        named = sorted(b for b in (blocks or ()) if b in others)
        if named:
            return {"ok": False, "stage": "plan", "code": "block_in_other_kernel",
                    "error": (f"{file_label}: 'blocks' names block id(s) {named}, which "
                              f"{'live' if len(named) > 1 else 'lives'} in another kernel ("
                              + ", ".join(f"block {b} in {others[b]}" for b in named)
                              + "); trace that kernel, or leave the block out")}
        if blocks is None:
            from . import rewrite as _rw
            n = len(_rw.scan_as_built(bytes(src).decode("latin-1"), file_label)[2])
            blocks = [b for b in range(int(counter_base), int(counter_base) + n) if b not in others]
    try:
        plan = build_plan(src, file_label=file_label, counter_base=counter_base, blocks=blocks, marks=marks,
                          skip_spans=held.other_spans if held else ())
    except InlineSassError as e:
        return {"ok": False, "stage": "plan", "code": e.code, "error": str(e), "detail": e.to_payload()}
    win = tid_window(grid, block, warp)
    lay = layout(max((p.id for p in plan.points), default=-1) + 1, win["stride"], iters, table_parts(plan))
    return _too_big(lay) or (plan, win, lay)


def _no_points(file_label: str, kernel: str, held: Optional[KernelBlocks]) -> Dict[str, Any]:
    """The refusal of a trace with nothing to record: no block point, ``__trace__`` call or CUDA operation."""
    others = held.others if held else {}
    if others and not held.own:
        homes = sorted(set(others.values()))
        return {"ok": False, "stage": "plan", "code": "no_points",
                "error": (f"{file_label}: {kernel} writes no __sass__ block of its own, and the "
                          f"file's blocks are in {', '.join(homes)}, which a trace of {kernel} never "
                          "runs. Trace one of those kernels, or use POST /api/trace for a "
                          "whole-kernel value trace.")}
    return {"ok": False, "stage": "plan", "code": "no_points",
            "error": (f"{file_label} has no trace point for this "
                      "selection: a block trace records __sass__ binders, "
                      "__trace__ calls and, with 'ops', the kernel's CUDA operations. Widen 'blocks', or use "
                      "POST /api/trace for a whole-kernel value trace.")}


def _point_key(p) -> tuple:
    """What a block point means, without where its text sits (the operation probes move columns)."""
    return (p.id, p.kind, p.phase, p.name, p.line, p.sass_expr, p.ref_expr, p.block, p.role, p.block_kind)


def split_ops(src: bytes, kernel: str, *, arch: str, file_label: str, first_id: int,
              parse_dir: str, includes: Optional[List[str]] = None, defines=None,
              split_builtin_reads: bool = False, lines: Optional[Tuple[int, int]] = None,
              project_dir: Optional[str] = None):
    """``src`` with a probe on every CUDA operation in ``kernel``'s own body, outside every block,
    ``__trace__`` and ``__mark__`` -> ``(text, subexpr rows, warnings)``, or a refusal dict. ``lines``
    ``(first, last)``, 1-based: only statements wholly on those source lines are probed.

    One split of one view of the text gives both twins the same probes with the same ids from
    ``first_id``, because the twins differ only inside the regions the split leaves as written. Every
    line keeps its number, so the manifest's lines and the block points' lines stay the user's. A helper's
    body is left as written too: an else body may call it, which would fire its probes a different number
    of times in each twin, so a call's value is recorded where the kernel makes the call. A statement left
    unprobed for holding a block, or kept whole to keep its line numbers, is named in a warning."""
    from .. import splitter
    from ..clang_setup import validate_defines
    from ..trace import part_subexpr
    from .rewrite import split_view

    def refuse(code: str, why: str) -> Dict[str, Any]:
        return {"ok": False, "stage": "split", "code": code,
                "error": (f"{file_label}: the CUDA operations of {kernel} could not be split for the "
                          f"trace ({why}); trace the blocks alone ('ops': false)")}
    try:
        text, view, regions = split_view(src, file_label=file_label)
    except InlineSassError as e:
        return refuse("ops_split", str(e))
    held = list(regions)
    if lines is not None:
        # every line outside the range is held as written, like a block
        starts = [0] + [m.end() for m in re.finditer(rb"\n", text)]
        first, last = int(lines[0]), int(lines[1])
        # a range past the end holds the whole file
        lo = starts[first - 1] if first <= len(starts) else len(text)
        hi = starts[last] if last < len(starts) else len(text)
        held += [r for r in ((0, lo), (hi, len(text))) if r[0] < r[1]]
    path = os.path.join(parse_dir, os.path.basename(file_label) or "twin.cu")
    try:
        split = splitter.split_source(
            path, src_override=view, arch=int("".join(c for c in arch if c.isdigit())) * 10,
            extra_includes=list(includes or []), instrument=True, instrument_keep=kernel,
            split_builtin_reads=split_builtin_reads,
            defines=validate_defines(defines)[0] or [], held=held, splice_src=text,
            probe_fn=PROBE_FN, first_id=first_id, source_label=file_label, project_dir=project_dir)
    except SourceNotUtf8 as e:          # by name, as a build refuses it (source_text.py)
        return {"ok": False, "stage": "split", "error": str(e), **e.reply_fields()}
    except Exception as e:     # the split refuses for the whole trace: a partial one would mislead
        return refuse("ops_split", f"{type(e).__name__}: {e}")
    traced = split.output_src.encode("utf-8")
    if traced.count(b"\n") != text.count(b"\n"):          # unreachable: the split keeps lines
        return refuse("internal", "the split moved a line, so the twins would name the wrong lines")

    def line(offset: int) -> int:
        return text.count(b"\n", 0, offset) + 1
    def holds_code(a: int, b: int) -> bool:
        """Does the statement [a, b) hold a region and code of its own beside it (not just its `;`)?"""
        inside = [(s, e) for s, e in regions if a <= s and e <= b]
        rest, pos = b"", a
        for s, e in inside:
            rest, pos = rest + text[pos:s], e
        return bool(inside) and bool((rest + text[pos:b]).replace(b";", b"").strip())
    warnings = [f"{file_label} line {line(a)}: the statement holds a __sass__ block, __trace__ or "
                "__mark__, so its CUDA operations are not recorded"
                for a, b in split.held_unsplit if holds_code(a, b)]
    warnings += [f"{file_label} line {line(a)}: the statement's CUDA operations are not recorded: it spans "
                 "lines and may read a line number (through a macro, __LINE__, assert or #line), which "
                 "recording them would change" for a, _b in split.kept_whole]
    rows = [part_subexpr(first_id + i, p) for i, p in enumerate(split.parts)]
    if not rows:
        warnings.append(f"{file_label}: no CUDA operation of {kernel} was found to record"
                        + (f" on {line_span(lines[0], lines[1])}" if lines is not None else ""))
    return traced, rows, warnings


def estimate(plan: TracePlan, points: int, lay: Dict[str, int], win: Dict[str, Any],
             reference: bool) -> Dict[str, Any]:
    """What a capture will hold, before it is built: its points, threads and firings, the records the
    table keeps at most, and the bytes each side reads back, with the slots per value of ``table_parts``."""
    block_points = len(plan.points)
    return {"points": points, "block_points": block_points, "ops": points - block_points,
            "threads": lay["stride"], "iters": lay["iters"],
            "records": points * lay["stride"] * lay["iters"], "parts": lay["parts"],
            "bytes": 16 + 16 * lay["total_slots"], "sides": 2 if reference else 1,
            "nthreads": win["nthreads"]}


def _too_big(lay: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """The refusal of a table no return path can carry, or None. The table comes back whole or not at all:
    refuse before a twin builds it; a worker with a smaller path refuses before the launch."""
    from .. import mcp_trace
    returnable = max(mcp_trace._MAX_TRACE_RETURN_BYTES,
                     mcp_trace._MAX_TRACE_VOLUME_RETURN_BYTES)
    cap = min(MAX_SLOTS, (returnable - 16) // SLOT_BYTES)
    if lay["total_slots"] <= cap:
        return None
    parts = f" x {lay['parts']} slots per value" if lay.get("parts", 1) > 1 else ""
    return {"ok": False, "stage": "plan", "code": "too_big",
            "error": (f"the probe table would need {lay['total_slots']} "
                      f"slots ({lay['points']} points x {lay['iters']} iterations x "
                      f"{lay['stride']} threads{parts}, plus a counter per point and thread), "
                      f"over the {cap} a trace can return. Trace one warp (warp: 0), fewer "
                      "blocks, or fewer iterations.")}


def _no_reference_why(plan: TracePlan) -> str:
    if not plan.blocks:
        return ("this source has no __sass__ or __trace_diff__ block, so there "
                "is nothing to compare a reference against; the trace points are __trace__ calls only.")
    missing = [b for b in plan.blocks if b not in plan.blocks_with_ref]
    return (f"block(s) {missing} carry no 'else {{ ... }}' reference body, so "
            "there is no second program to compare against. Add one to each block (help "
            "{topic: \"inline_sass\"} shows the else body) "
            "— a partial reference build cannot compile, and a partial diff would mislead.")


class _OneDispatch:
    """The two sides' launches as one ``run_cubin_batch``, so one container runs both: one GPU,
    and so one sm_side map for the twins. Each side's ``run_trace_mcp`` hands its item to
    :meth:`send` (its ``dispatch=``). The reference side waits there for its result; the SASS
    side, which runs in the caller's thread and so under the caller's boundary and posture,
    waits for the reference's item and sends both. A side goes out alone, as a trace's single
    launch does, when its peer left without a launch (:meth:`leave`: it refused or failed
    first), when it sends a second time (run_trace_mcp's one retry after a stale staged cubin),
    or when the pair does not fit one dispatch (:meth:`_fits`). Two such launches may land on two
    GPUs, which :func:`_unlike_inputs` still judges."""

    SIDES = ("sass", "ref")         # the batch's order; the first one sends it
    ALONE = object()                # a side's answer that says: send your own item

    def __init__(self, gpu_type):
        self.gpu_type = gpu_type
        self.turn = threading.Condition()
        self.items: Dict[str, dict] = {}        # a side's first item
        self.results: Dict[str, Any] = {}       # a side's result, the batch's exception, or ALONE
        self.left: set = set()                  # sides that will send no first item any more

    def leave(self, name: str) -> None:
        """``name`` is done. A peer still waiting on it goes out alone, whatever ended it."""
        peer = self.SIDES[1 - self.SIDES.index(name)]
        with self.turn:
            self.left.add(name)
            self.results.setdefault(peer, self.ALONE)
            self.turn.notify_all()

    def send(self, name: str, item: dict) -> dict:
        sender, waiter = self.SIDES
        with self.turn:
            first = name not in self.items
            if first:
                self.items[name] = item
                self.turn.notify_all()
                if name == waiter:
                    self.turn.wait_for(lambda: name in self.results)
                else:
                    self.turn.wait_for(lambda: waiter in self.items or waiter in self.left)
                    if waiter in self.items and waiter not in self.results:
                        return self._send_both()
                    self.results[name] = self.ALONE
            got = self.results.get(name, self.ALONE) if first else self.ALONE
        if got is self.ALONE:
            return self._send_alone(name, item)
        if isinstance(got, BaseException):
            raise got
        return got

    def _send_alone(self, name: str, item: dict) -> dict:
        from .. import kbox_client, stages
        from rsi_core import mcp as _mcp
        stages.progress("dispatching", f"1 launch on {self.gpu_type or 'the selected GPU'}: the "
                                       f"{name} side in a call of its own")
        return kbox_client.run_cubin(item, gpu_type=self.gpu_type, posture=_mcp.posture())

    def _send_both(self) -> dict:
        """The SASS side's turn, with ``turn`` held on entry and exit: both items in one call,
        each side's answer published whatever ends the call, so the waiting side never hangs."""
        from .. import kbox_client, stages
        from rsi_core import mcp as _mcp
        sender, waiter = self.SIDES
        pair = [self.items[n] for n in self.SIDES]
        if not self._fits(pair):
            self.results.update({n: self.ALONE for n in self.SIDES})
            self.turn.notify_all()
            self.turn.release()
            try:
                return self._send_alone(sender, pair[0])
            finally:
                self.turn.acquire()
        answers = {n: RuntimeError("the block trace's one dispatch ended without an answer")
                   for n in self.SIDES}
        self.turn.release()
        try:
            stages.progress("dispatching", f"2 launches on {self.gpu_type or 'the selected GPU'}:"
                                           " the two sides in one call, so one GPU runs both")
            answers = dict(zip(self.SIDES, kbox_client.run_cubin_batch(
                pair, gpu_type=self.gpu_type, posture=_mcp.posture())))
        except BaseException as e:              # noqa: BLE001  (an interrupt too: the waiter must wake)
            # the waiting side gets an error of its own kind, never the caller's interrupt
            answers = {sender: e, waiter: e if isinstance(e, Exception) else RuntimeError(
                "the block trace's one dispatch was interrupted")}
            raise
        finally:
            self.turn.acquire()
            self.results.update(answers)
            self.turn.notify_all()
        return answers[sender]

    def _fits(self, pair: list) -> bool:
        """Whether the two items may share one dispatch. They must run in separate CUDA contexts,
        as two dispatches did, so the box must know ``own_session`` (set here on both); their
        request must fit the size one item may have; and their two timeouts must fit the task
        time the box gives one dispatch, where it says one."""
        from .. import kbox_client, mcp_exec
        from ..kbox_shapes import _TASK_TIMEOUT_KEY
        try:
            caps = kbox_client._caps_peek()
        except Exception:                       # noqa: BLE001  (not known: two dispatches)
            return False
        if caps.get("run_cubin_own_session") is not True:
            return False
        if mcp_exec.dispatch_limit_refusal(pair) is not None:
            return False
        task = caps.get(_TASK_TIMEOUT_KEY)
        # each item's own watchdog, plus room for its worker's start and a kill's salvage reads
        need = sum(float(it.get("eval_timeout_s") or 0.0) + 5.0 for it in pair)
        if isinstance(task, (int, float)) and not isinstance(task, bool) and need > task > 0:
            return False
        for it in pair:
            it["own_session"] = True
        return True


def _unlike_inputs(sass: dict, ref: dict) -> Optional[Dict[str, Any]]:
    """A refusal when the two sides' kernels read different inputs, else None, by the one rule
    for that (trace.input_identity: the captures' input fingerprints). The sides usually share
    one dispatch (_OneDispatch); when each went out alone, a boundary may have handed each
    another GPU (Modal's containers do): a side whose
    sm_side map was measured in its own container reads its own chip's map, and its fingerprint
    hashes that map. Chips whose maps are the same bytes feed both twins the same inputs. A table
    measured per launch (page_side) is in the fingerprint by its fill alone, so it never differs."""
    from .. import trace as trace_mod
    same, why = trace_mod.input_identity(sass, ref)
    if same:
        return None
    chips = [((side.get("execution") or {}).get("gpu") or {}).get("uuid") for side in (sass, ref)]
    return {"ok": False, "stage": "inputs", "side": "ref", "code": "block_trace_unlike_inputs",
            "detail": {"why": why, "ran_on": {"sass": chips[0], "ref": chips[1]}},
            "error": (f"the two sides did not read the same inputs ({why}), so their diff would "
                      f"compare unlike captures. The SASS side ran on GPU {chips[0]} and the "
                      f"reference on GPU {chips[1]}: the two sides went out as two launches "
                      "this time, and when the boundary hands each another GPU whose sm_side map "
                      "differs, each side reads its own chip's map. Nothing is wrong with the kernel: run "
                      "the block trace again, or trace on a boundary that keeps one GPU between "
                      "launches")}


def _finish(out: Dict[str, Any], *, reports, build_meta, want_ref: bool, ref_why, t0: float,
            aside=frozenset()) -> Dict[str, Any]:
    """The diff of two captures that started from the same L2 state (a mismatch refuses; an unconfirmed
    side only warns), the reference note and the truncation list."""
    from .. import trace as trace_mod
    l2 = l2_note = None
    if out.get("ref") is not None:
        l2 = {"sass": out["sass"].get("l2_start"), "ref": out["ref"].get("l2_start")}
        if "unconfirmed" in l2.values():
            # a hung side echoed nothing: the diff is still made, with a warning
            l2_note = (f"the two sides' L2 start states are not confirmed like "
                       f"for like (the sass side {l2['sass']!r}, the reference "
                       f"{l2['ref']!r}): a side whose launch hung echoed none, so this "
                       "diff may compare captures that started from different caches")
        elif l2["sass"] != l2["ref"]:
            return {"ok": False, "stage": "l2-start", "side": "ref",
                    "error": (f"the two sides started from different L2 states "
                              f"(the sass side {l2['sass']!r}, the reference "
                              f"{l2['ref']!r}), so their diff would compare "
                              f"unlike captures")}
        out["l2_start"] = dict(l2)
        if l2_note:
            out.setdefault("warnings", []).append(l2_note)
        unlike = _unlike_inputs(out["sass"], out["ref"])
        if unlike is not None:
            return unlike
    out.setdefault("ref", None)
    out["reference"] = {"built": want_ref, "why": ref_why}
    out["sass_build"] = build_meta.get("sass", {})
    trunc = [x for side in reports.values() for x in side.get("truncated", [])]
    if trunc:
        out["truncated"] = trunc
    if want_ref and out.get("ref") is not None:
        # the diff tells the reference from the SASS by this stamp (persist adds the rest)
        for side in ("sass", "ref"):
            out[side]["block_trace"] = dict(out[side].get("block_trace") or {}, side=side, capture=out.get("capture"))
        out["diff"] = trace_mod.diff_traces(out["sass"], out["ref"], aside=aside)
        if isinstance(out["diff"], dict) and l2 is not None:
            out["diff"]["l2_start"] = dict(l2)
            if l2_note:
                out["diff"].setdefault("warnings", []).append(l2_note)
    else:
        out["diff"] = None
    out["elapsed_ms"] = round((time.monotonic() - t0) * 1e3, 1)
    return out


def run_block_trace(src: bytes, kernel: str, *, arch: str,
                    file_label: str, workdir: str,
                    grid=(1, 1, 1), block=(32, 1, 1), smem: int = 0,
                    warp: Optional[int] = 0, timeout: float = 5.0,
                    gpu_type: Optional[str] = None,
                    nvcc_flags: Optional[List[str]] = None,
                    includes: Optional[List[str]] = None,
                    counter_base: int = 0,
                    sb_scope: Optional[str] = None,
                    reference: bool = True,
                    blocks: Optional[Sequence[int]] = None,
                    marks: bool = True,
                    iters: int = DEFAULT_ITERS,
                    dims: Optional[dict] = None,
                    finalize_args=None,
                    verify_execution=None,
                    symbol: Optional[str] = None,
                    cooperative: bool = False,
                    cluster: Optional[List[int]] = None,
                    pack_groups: Optional[Dict[int, str]] = None,
                    source_dir: Optional[str] = None,
                    defines: Optional[Dict[str, Any]] = None,
                    mode: Optional[str] = None, mode_level: Any = None,
                    ops: bool = False, split_builtin_reads: bool = False,
                    lines: Optional[Tuple[int, int]] = None,
                    plan_only: bool = False,
                    project_dir: Optional[str] = None,
                    copies: Optional[Dict[str, str]] = None,
                    sass_values: Optional[Dict[Any, Any]] = None,
                    own_apply: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    """Capture and diff one kernel's ``__sass__`` block boundaries -> a ``lineinfo-split/blocktrace@1``
    dict; ``ok: false`` carries ``stage``/``error`` in the words of whatever refused.

    ``nvcc_flags`` are the caller's (None: the fast-math default every surface compiles with): a
    value trace builds with only the server's safe set; ``defines``
    ({NAME: value}) the build's, which both twins compile with. ``includes`` are
    the trace's own header-search directories, scanned like a value trace's own ``-I``. ``source_dir`` is
    where every twin's source is written and compiled (a project tree's copy, at the main's place), so
    its quoted includes resolve as they did in the build. ``project_dir`` (default ``source_dir``) is the
    directory of the person's own source when the twins are written elsewhere, as the CLI's and a single
    source's on the serve are: a header under it that a twin's compile read and that is not UTF-8 is
    refused by name after that compile, whose cubin is then unused, with or without ``ops`` (the reported case,
    the reported case), while one from a library on an ``-I``, or found only through an ``-I`` into a subdirectory of
    it, builds with its own bytes. ``copies`` maps a private copy of a directory that the compiles read
    (the serve's ``source_tree.*``, or its copy of a tree) to the directory it copies, so a header read
    from a copy of the project is held to the rule as the project's. A source whose blocks lack an
    ``else`` still
    traces the SASS side; ``reference`` says why the other is missing. ``mode`` and ``mode_level``: the
    SASS twin's scheduling preset and its level (``build_sass_side``). ``ops``: both twins also probe
    every CUDA operation of the kernel outside its blocks (``split_ops``, with the artifact's split
    flags), so one capture holds the kernel's values and the block checks, and the diff shows where
    the two programs part; ``lines`` limits them to a source line range. ``plan_only``: the capture's
    size (``estimate``) once the probes are planned, with nothing built or run. ``sass_values``: the
    defines the SASS twin's ``#NAME`` rows read, keyed by kernel symbol, as an inline SASS apply binds them
    (``driver.match_and_patch``; docs/PLAN_DEFINES.md §4). ``own_apply``: the author's exact apply, which an
    exact SASS twin is held to (``build_sass_side``)."""
    from .. import mcp_trace

    t0 = time.monotonic()
    src = bytes(src)
    file_label = _source_label(file_label)
    nvcc_flags = with_default_math(None) if nvcc_flags is None else list(nvcc_flags)
    # the value trace's compile gates, before any build; both twins check them again at the seam
    gate = (trace_scan._trace_flags_refusal(nvcc_flags)
            or trace_scan._header_search_refusal(
                [a for d in (includes or ()) for a in ("-I", d)])
            or trace_scan._toolchain_refusal(list(nvcc_flags or [])))
    if gate is not None:
        return {"ok": False, "stage": "compile", "code": gate.get("code"), "error": gate["reason"]}
    # plan and patch only the blocks the traced kernel holds, so another kernel's block can
    # neither refuse the build nor be named in a hint
    try:
        held = kernel_blocks(src, kernel, file_label=file_label, counter_base=counter_base)
    except InlineSassError:
        held = None                     # build_plan refuses the same text in its own words
    got = _plan_trace(src, file_label=file_label, counter_base=counter_base, blocks=blocks,
                      marks=marks, grid=grid, block=block, warp=warp, iters=iters,
                      held=held, kernel=kernel)
    if isinstance(got, dict):
        return got
    plan, win, lay = got
    subexprs = plan.subexprs()
    # what both twins are rewritten from, and the plan whose __trace__ sites are found in it
    twin_src, twin_plan = src, plan
    op_warnings: List[str] = []

    def with_ops():
        """The CUDA operations outside the blocks, probed beside them: ``(twin_src, twin_plan, op_rows,
        warnings, lay)``, or a refusal dict."""
        made = split_ops(src, kernel, arch=arch, file_label=file_label, first_id=len(subexprs),
                         parse_dir=source_dir or os.path.join(workdir, "parse"),
                         includes=includes, defines=defines,
                         split_builtin_reads=split_builtin_reads, lines=lines,
                         # the person's headers are refused by name where they are, not in the parse dir
                         project_dir=project_dir or source_dir)
        if isinstance(made, dict):
            return made
        probed, op_rows, warnings = made
        # the probes moved columns but no line: the plan of the probed text must be the user's
        try:
            probed_held = kernel_blocks(probed, kernel, file_label=file_label, counter_base=counter_base)
        except InlineSassError:
            probed_held = None
        again = _plan_trace(probed, file_label=file_label, counter_base=counter_base, blocks=blocks,
                            marks=marks, grid=grid, block=block, warp=warp, iters=iters,
                            held=probed_held, kernel=kernel)
        if isinstance(again, dict):
            return again
        if [_point_key(p) for p in again[0].points] != [_point_key(p) for p in plan.points]:
            return {"ok": False, "stage": "plan", "code": "internal",
                    "error": (f"{file_label}: the block points of the operation-probed text differ "
                              "from the source's, so the two captures would not align; refusing")}
        # an operation's vector value widens the table from the start, so the first build fits it
        wide = layout(len(subexprs) + len(op_rows), win["stride"], iters, table_parts(plan, op_rows))
        return probed, again[0], op_rows, warnings, wide

    if ops:
        made = with_ops()
        if isinstance(made, dict):
            return made
        twin_src, twin_plan, op_rows, op_warnings, lay = made
        subexprs += op_rows
        big = _too_big(lay)
        if big is not None:
            return big
    if len(subexprs) == 0:
        return _no_points(file_label, kernel, held)
    want_ref = bool(reference) and plan.reference_possible
    if plan_only:
        est = estimate(plan, len(subexprs), lay, win, want_ref)
        if not ops:
            # the blocks only: what the CUDA operations would have added, so the page can say what skipping
            # them saves (nothing is built or run either way)
            made = with_ops() if len(subexprs) else None
            if made is not None and not isinstance(made, dict):
                full = estimate(plan, len(subexprs) + len(made[2]), made[4], win, est["sides"] > 1)
                est["with_ops"] = {k: full[k] for k in ("ops", "records", "bytes")}
        return {"ok": True, "plan_only": True, "kernel": kernel,
                **({"warnings": op_warnings} if op_warnings else {}), "estimate": est}
    # scoped only when the kernel writes a __sass__ block itself; otherwise the whole file is patched as
    # before, because a block in a __device__ helper may be the only one the kernel inlines
    patch_functions = ([symbol or kernel] if held and any(b in plan.sass_blocks for b in held.own)
                       else None)
    ref_why = _no_reference_why(plan) if reference and not want_ref else None

    os.makedirs(workdir, exist_ok=True)
    try:
        twin = parse_twin(src, want_ref, file_label=file_label,
                          workdir=os.path.join(workdir, "parse"),
                          counter_base=counter_base, source_dir=source_dir)
    except OSError as e:
        return {"ok": False, "stage": "compile", "error": str(e)}
    try:
        # the trace keeps it as the source it shows, so never with a byte replaced; both callers
        # (blocktrace_ops, cli trace --scope block) refuse such a file before this
        source_text = utf8_text(src, file_label)
    except SourceNotUtf8 as e:
        return {"ok": False, "stage": "source", "error": str(e), **e.reply_fields()}
    build_meta: Dict[str, Any] = {}
    reports: Dict[str, Dict[str, Any]] = {}
    refusal: Dict[str, Any] = {}

    # A build refusal on either side stops the other before its GPU capture: each side records whether it
    # built and holds its capture until the peer has. The wait is unbounded on purpose: _run_side's finally
    # always sets the event, and a build that never returns already holds the call. A bounded wait let a side
    # launch before its slow peer refused; failing closed refused good slow builds.
    _events = {"sass": threading.Event(), "ref": threading.Event()} \
        if want_ref else {}
    _built: Dict[str, bool] = {}

    def _barrier(name, cub, err):
        """Record this side's build, signal it, and hold the capture until the peer has built; a peer's
        refusal becomes a ``peer_refused`` error, so run_trace_mcp returns before any launch."""
        if not _events:
            return cub, err
        _built[name] = err is None and cub is not None
        _events[name].set()
        if err is not None:
            return cub, err
        peer = "ref" if name == "sass" else "sass"
        _events[peer].wait()
        # the peer recorded its outcome before it set its event
        if _built.get(peer) is not True:
            return None, {"error": "peer_build_refused", "peer": peer,
                          "reason": (f"the {peer} side's build refused, so "
                                     f"the {name} side did not run on the GPU; the refusal "
                                     f"is reported in the {peer} side's own words"),
                          "peer_refused": True}
        return cub, err

    # each side's own table: a traced value wider than one slot widens it
    lays = {"sass": dict(lay), "ref": dict(lay)}

    def _side(name):
        side_lay = lays[name]

        def build(ctx, again):
            """This side's twin -> ``(cubin, None)`` or ``(None, its refusal)``; ``again``: a rebuild."""
            # only a __sass__ block needs patching: __trace_diff__-only files are plain CUDA on both sides
            if name == "sass" and plan.sass_blocks:
                refusal.pop("r", None)          # a retry's refusal is its own
                cub, meta = build_sass_side(
                    twin_src, twin_plan, ctx, file_label=file_label, workdir=workdir,
                    sb_scope=sb_scope, counter_base=counter_base, source_dir=source_dir,
                    functions=patch_functions, mode=mode, mode_level=mode_level, sass_values=sass_values,
                    own_apply=own_apply)
                if cub is None and isinstance(meta, dict):
                    return None, meta
                if cub is None:
                    r = meta
                    refusal["r"] = r
                    return None, {
                        "error": "unsupported",
                        "reason": (r.reason if r is not None else
                                   "the SASS twin could not be patched"),
                        "code": getattr(r, "code", None),
                        "detail": getattr(r, "detail", None)}
                build_meta["sass"] = meta
                return cub, None
            which = "ref" if name == "ref" else "plain"
            cub, meta = build_plain_side(
                twin_src, twin_plan, ctx, which=which, file_label=file_label,
                workdir=os.path.join(workdir, which),
                counter_base=counter_base, source_dir=source_dir, again=again)
            if cub is None:
                return None, {"error": "compile", **meta}
            build_meta[name] = meta
            return cub, None

        def prebuilt(ctx):
            again = False
            while True:
                cub, err = build(dict(ctx, nvcc_flags=nvcc_flags or [],
                                      includes=list(includes or []), layout=side_lay,
                                      tid_lo=win["tid_lo"], tid_mode=win["tid_mode"],
                                      gate=win["gate"], project_dir=project_dir or source_dir,
                                      copies=copies), again)
                more = _wider(err, side_lay["parts"])
                if more is None:
                    break
                # a traced value has more 8-byte parts than its slots: build again with one each
                again = True
                side_lay.update(layout(side_lay["points"], side_lay["stride"], side_lay["iters"], more))
                big = _too_big(side_lay)
                if big is not None:
                    cub, err = None, {"error": "too_big", "stage": "plan", "code": "too_big",
                                      "reason": big["error"]}
                    break
            ctx["capacity"] = side_lay["total_slots"]     # the buffer the run gets
            return _barrier(name, cub, err)
        # declared, so run_trace_mcp's prebuilt path admits this provider
        return mcp_trace.scanned_prebuilt(prebuilt)

    out: Dict[str, Any] = {
        **({"warnings": list(op_warnings)} if op_warnings else {}),
        "ok": True, "schema": TRACE_SCHEMA, "kernel": kernel,
        "file": file_label, "points": subexprs,
        "blocks": sorted(plan.blocks),
        "blocks_with_ref": sorted(plan.blocks_with_ref),
        "traced_blocks": sorted({p.block for p in plan.points
                                 if p.block is not None}),
        "capture": {"iters": lay["iters"], "stride": lay["stride"], "ops": bool(ops),
                    "tid_lo": win["tid_lo"], "warp": warp,
                    "nthreads": win["nthreads"],
                    "iteration_model": iteration_model(lay["iters"])},
    }
    if plan.exits:
        # the traced blocks whose SASS body may EXIT, by the EXIT's source line
        out["exits"] = {str(b): line for b, line in sorted(plan.exits.items())}
    exits = exit_points(plan)
    fired_boxes: Dict[str, Dict[str, Any]] = {"sass": {}, "ref": {}}
    one_dispatch = _OneDispatch(gpu_type) if want_ref else None

    def _run_side(name: str):
        rep: Dict[str, Any] = {}
        reports[name] = rep
        try:
            t = mcp_trace.run_trace_mcp(
                twin, kernel, arch=arch, grid=tuple(grid), block=tuple(block),
                workdir=os.path.join(workdir, "run_" + name),
                timeout=timeout, capacity=lays[name]["total_slots"], gpu_type=gpu_type,
                smem=smem, warp=-1, dims=dims, finalize_args=finalize_args,
                pack_groups=pack_groups, verify_execution=verify_execution,
                symbol=symbol, nvcc_flags=list(nvcc_flags or []), defines=defines,
                # the parameter parse reads the twin from its own directory, like the builds
                **({"includes": list(includes)} if includes else {}),
                cooperative=cooperative, cluster=cluster, prebuilt=_side(name),
                **({"dispatch": lambda item: one_dispatch.send(name, item)}
                   if one_dispatch is not None else {}),
                probe_wire=block_wire(lays[name], win["tid_lo"], rep,
                                      block_threads=int(block[0]) * int(block[1])
                                      * int(block[2]),
                                      exits=exits, fired_box=fired_boxes[name]),
                subexprs=subexprs, source_text=source_text)
        finally:
            # release the peer's wait whatever happened, so it never launches beside an unbuilt side
            if _events and not _events[name].is_set():
                _built.setdefault(name, False)
                _events[name].set()
            if one_dispatch is not None:
                one_dispatch.leave(name)        # a peer waiting to send with this side goes alone
        if t is None:
            return None, {"ok": False, "stage": "driver", "side": name,
                          "error": ("could not build a launch driver (the "
                                    "kernel's parameters were not "
                                    "recognized)")}
        if isinstance(t, dict) and t.get("error"):
            bad = {"ok": False, "stage": t.get("stage", t["error"]),
                   "side": name,
                   "error": t.get("reason") or t.get("error_text")
                   or _clip_stderr(t.get("stderr", ""), 2000, 800) or t["error"]}
            for k in ("hint", "gpu", "launch", "detail", "code",
                      "peer_refused", "file", "line", "offset"):
                if t.get(k) is not None:
                    bad[k] = t[k]
            if name == "sass" and refusal.get("r") is not None:
                _refusal_hint(bad, plan, blocks, lay["iters"], getattr(refusal["r"], "code", None))
            return None, bad
        if rep.get("error"):
            # a short buffer decodes to zero records, and two of those would diff as identical
            return None, {"ok": False, "stage": "readback", "side": name,
                          "error": rep["error"] + " — the capture is not "
                                   "usable, so no verdict is reported"}
        t["side"] = name
        t["build"] = build_meta.get(name, {})
        exited = rep.pop("exited", None)
        if exited is not None and not t.get("deadlock"):
            # a complete capture: a lane that entered more often than it came out EXITed
            t["exited"] = exited
        elif exited:
            notes = [rep["exited_unknown"]] if rep.get("exited_unknown") else []
            notes.append(f"{len(exited)} lane(s) entered a block that may EXIT more often than they came out, "
                         "but the kernel did not complete, so they may be stuck in it rather than exited")
            rep["exited_unknown"] = "; ".join(notes)
        t["firing"] = rep
        return t, None

    # The ref side is only a compile and a capture, so it runs beside the sass side's patch chain. The sass
    # side's refusal wins when both fail (its hint carries the diagnosis).
    ref_box: Dict[str, Any] = {}
    ref_thread = None
    if want_ref:
        def _ref() -> None:
            try:
                # the caller's boundary selection, which a thread lacks (it is thread-local): the
                # side's readback and its own sends must go where the caller's do
                with _mcp.using(boundary):
                    ref_box["trace"], ref_box["bad"] = _run_side("ref")
            except Exception as e:      # fail closed in the ref side's name
                ref_box["trace"], ref_box["bad"] = None, {
                    "ok": False, "stage": "driver", "side": "ref",
                    "error": f"{type(e).__name__}: {e}"}
        from rsi_core import mcp as _mcp
        boundary = _mcp.selected_boundary() or _mcp.UNNAMED         # as kbox_client pins a thread
        # a copied context carries the request's scopes (the L2 start state) into the thread
        ref_thread = threading.Thread(target=contextvars.copy_context().run,
                                      args=(_ref,), daemon=True,
                                      name="blocktrace-ref")
        ref_thread.start()
    try:
        t_sass, bad = _run_side("sass")
    finally:
        # the ref capture must never outlive this call into a reused workdir
        if ref_thread is not None:
            ref_thread.join()
    if bad is not None:
        # a sass side that stood down for the ref build's refusal reports the ref's reason
        if bad.get("peer_refused") and ref_box.get("bad") is not None:
            return ref_box["bad"]
        return bad
    out["sass"] = t_sass
    if ref_thread is not None:
        if ref_box.get("bad") is not None:
            return ref_box["bad"]
        out["ref"] = ref_box.get("trace")
    aside = exit_aside(t_sass.get("exited") or [], fired_boxes["sass"].get("fired"),
                       fired_boxes["ref"].get("fired") if out.get("ref") is not None else None,
                       win["tid_lo"], lay["iters"])
    return _finish(out, reports=reports, build_meta=build_meta, want_ref=want_ref, ref_why=ref_why, t0=t0,
                   aside=aside)


def iteration_model(iters: int) -> str:
    """The capture's ``iteration_model`` words; trace_view reads the ``last firing`` prefix."""
    if iters > 1:
        return f"first {iters} firings per thread (fired[] counts them all)"
    return "last firing per thread (fired[] counts them all)"


# Refusals the traced build's probes cannot cause; every other refusal may be theirs, since the user's own
# build differs only by the probes.
_NOT_THE_PROBES = frozenset({"REFUSED_SYNTAX", "REFUSED_REF", "REFUSED_ARCH",
                             "REFUSED_UNAVAILABLE"})
# ...and the ones the iters > 1 count load cannot cause: the probe compiles at every table shape
_NOT_THE_LOAD = _NOT_THE_PROBES | {"REFUSED_COMPILE"}


def _refusal_hint(bad: Dict[str, Any], plan: TracePlan, selected, iters: int,
                  code: Optional[str]) -> None:
    hint = _sched_hint(plan, selected, iters, code)
    if hint is not None:
        bad["hint"] = hint


def _sched_hint(plan: TracePlan, selected, iters: int = DEFAULT_ITERS,
                code: Optional[str] = "REFUSED_SCHED") -> Optional[str]:
    """What to try when the traced patch is refused, or None when its probes cannot be the cause. Fewer
    probes is the user's lever; with ``iters > 1`` the count load every probe gained comes first."""
    if code in _NOT_THE_PROBES:
        return None
    if code == "REFUSED_COMPILE":
        return ("the traced build adds probe calls to the source, and it did "
                "not compile (REFUSED_COMPILE): if the source builds on its own, a traced value "
                "the probe cannot take by value is the cause, and the compiler's message names it"
                + (". Trace without the __trace__ points ('marks': false) to "
                   "check." if plan.sites else "."))
    lead = ("the traced build adds probe instructions the scheduler-of-record "
            "could not place around the patch" if code == "REFUSED_SCHED" else
            "the traced build adds probe instructions around the patch, and "
            f"the patch was refused ({code or 'no code'})")
    hint = _probe_hint(plan, selected, lead)
    if iters > 1 and code not in _NOT_THE_LOAD:
        return (f"this trace keeps {iters} iterations per point, which gives "
                "every probe a load of its firing count that the patched schedule must cover. Trace "
                "with 'iters': 1 (--iters 1, or the CUDA trace tab's loop iterations box) to keep each "
                "point's last iteration without that load. Otherwise: " + hint)
    return hint


def _probe_hint(plan: TracePlan, selected, lead: str) -> str:
    traced = sorted({p.block for p in plan.points if p.block is not None})
    if selected is None and len(traced) > 1:
        return (lead + ". Trace ONE block at a time — 'blocks': "
                f"[{traced[0]}] — which is also the question this tool answers best.")
    if plan.sites:
        return (lead + ". Drop the __trace__ points for this run ('marks': "
                "false) to leave only the block's own binders.")
    return (lead + ". This block's own binders are already the smallest "
            "capture; the engine's message names the rows it could not place.")

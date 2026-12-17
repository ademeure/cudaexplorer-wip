"""Registers and local memory per kernel, and what changed between builds.

cuobjdump's numbers do not say how many LDL/STL rows a kernel has, which source lines make them
or whether the last edit did. This answers from what a build holds, with no new disassembly: the
artifact's decoded rows (``split_insns``, each with file and line), the cubin's
EIATTR_MAXREG_COUNT (the ptxas register cap; 255 = none), and the PTX, where a kernel with no
``.local`` state and no call can only get LDL/STL from spills (``kind`` ``spills``, else
``spills_or_arrays``). Row bytes come from the width modifier (.U8/.S8 1, .U16/.S16 2, .64 8,
.128 16, none 4). Advisory: callers turn exceptions into notes. Reply shape:
docs/HEADLESS.md "Registers, local memory and the instruction census".
"""
from __future__ import annotations

import collections
import os
import re
import struct
import threading
from typing import Dict, Iterable, List, Optional, Tuple

from rsi_core import forksafe

#: per-reply bounds: lines per kernel, kernels with lines, diffed kernels, text and file tails
TOP_LINES = 5
TOP_KERNELS = 8
DIFF_KERNELS = 16
TEXT_MAX = 48
FILE_MAX = 40
#: source lines listed per kernel where live registers peak
LIVE_LINES = 3
#: a previous artifact bigger than this is not read for vs_previous (sass_diff answers it)
PREV_ARTIFACT_MAX = 8 << 20

_LOCAL_OPS = ("LDL", "STL")
_WIDTHS = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "64": 8, "128": 16}
_PRED = re.compile(r"^@!?U?P\w+\s+")
_EIATTR_MAXREG_COUNT = 0x1B
_EIFMT_HVAL = 0x03


def local_op(sass: str) -> Optional[Tuple[str, int]]:
    """``("LDL" | "STL", bytes)`` for one SASS row text, else None."""
    if not sass or ("LDL" not in sass and "STL" not in sass):
        return None
    words = _PRED.sub("", sass.strip()).split()
    if not words:
        return None
    parts = words[0].rstrip(";").split(".")
    if parts[0] not in _LOCAL_OPS:
        return None
    width = next((_WIDTHS[m] for m in parts[1:] if m in _WIDTHS), 4)
    return parts[0], width


_ADDR_BASE = re.compile(r"\[\s*(U?R(?:\d+|Z))\b")


def local_dyn(sass: str) -> bool:
    """The LDL/STL address is computed (base register other than R1): spills and constant-index
    arrays use ``[R1+imm]``, a run-time index another register."""
    m = _ADDR_BASE.search(sass or "")
    return bool(m) and m.group(1) != "R1"


def count_rows(sasses: Iterable[str]) -> Dict[str, int]:
    """``{ldl, stl, ldl_bytes, stl_bytes}`` over SASS row texts."""
    out = {"ldl": 0, "stl": 0, "ldl_bytes": 0, "stl_bytes": 0}
    for s in sasses:
        got = local_op(s) if isinstance(s, str) else None
        if got:
            k = got[0].lower()
            out[k] += 1
            out[k + "_bytes"] += got[1]
    return out


def reg_caps(cubin: bytes) -> Dict[str, int]:
    """``{kernel: EIATTR_MAXREG_COUNT}`` from each ``.nv.info.<kernel>``."""
    from . import cubin_cluster as cc
    out: Dict[str, int] = {}
    secs = cc._sections(cubin)
    for name, (_i, h) in secs.items():
        if not name.startswith(".nv.info."):
            continue
        data = bytes(cubin[h[4]:h[4] + h[5]])
        for fmt, attr, val in cc.nvinfo_records(data):
            if attr == _EIATTR_MAXREG_COUNT and fmt == _EIFMT_HVAL \
                    and len(val) == 2:
                out[name[len(".nv.info."):]] = struct.unpack("<H", val)[0]
    return out


_PTX_FN = re.compile(r"^[ \t]*(?:\.visible[ \t]+|\.weak[ \t]+|\.extern[ \t]+)*"
                     r"\.(?:entry|func)\b", re.M)
_PTX_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_PTX_LOCAL = re.compile(r"\.local\b|__local_depot")
_PTX_LEAD = re.compile(r"^(?:\s*[\w$]+\s*:)*\s*(?:@!?%\w+\s+)?")
_PTX_CALL = re.compile(r"call(?:\.uni)?\b")


def _ptx_statements(body: str) -> Iterable[str]:
    """``body``'s statements, comments gone, labels and guards dropped."""
    # directives end at the newline, not ';', so a following call starts its own statement
    for st in re.split(r"[;{}\n]", _PTX_COMMENT.sub(" ", body)):
        st = _PTX_LEAD.sub("", st, count=1).strip()
        if st:
            yield st


def _ptx_body(ptx: Optional[str], symbol: str) -> Optional[str]:
    """``symbol``'s PTX function text, or None when missing."""
    if not isinstance(ptx, str) or not ptx:
        return None
    for m in _PTX_FN.finditer(ptx):
        head = ptx[m.end():m.end() + 4096]
        hm = re.match(r"\s*(?:\([^)]*\)\s*)?([\w$]+)", head)
        if not hm or hm.group(1) != symbol:
            continue
        nxt = _PTX_FN.search(ptx, m.end())
        return ptx[m.end():nxt.start() if nxt else len(ptx)]
    return None


def ptx_has_local(ptx: Optional[str], symbol: str) -> Optional[bool]:
    """``symbol``'s PTX declares or touches ``.local`` state or calls a function (a callee's
    locals may be inlined); None when the PTX is missing."""
    body = _ptx_body(ptx, symbol)
    if body is None:
        return None
    return any(_PTX_LOCAL.search(st) or _PTX_CALL.match(st)
               for st in _ptx_statements(body))


_PTX_DEPOT = re.compile(r"\.local\b[^;]*?__local_depot\w*\s*\[\s*(\d+)\s*\]")
_PTX_ARRAY_BASE = re.compile(r"add\.[us]64\s+%\w+\s*,\s*%SPL?\s*,\s*(\d+)")


def ptx_local_arrays(ptx: Optional[str], symbol: str) -> Optional[dict]:
    """``{bytes, n}``: the ``__local_depot`` size and the number of distinct array bases taken
    from it (at least 1); None when there is none."""
    body = _ptx_body(ptx, symbol)
    if body is None:
        return None
    text = _PTX_COMMENT.sub(" ", body)
    sizes = [int(m.group(1)) for m in _PTX_DEPOT.finditer(text)]
    if not sizes or not sum(sizes):
        return None
    bases = {m.group(1) for m in _PTX_ARRAY_BASE.finditer(text)}
    return {"bytes": sum(sizes), "n": max(1, len(bases))}


class _Texts:
    """Stripped source text by (file, line): by path, else by a basename only one file has."""

    def __init__(self, art: dict):
        self._src: Dict[str, str] = {}
        self._unknown: set = set()          # paths whose line numbers are unknown (the producer's stamp)
        by_base: Dict[str, List[str]] = {}
        for f in art.get("files") or []:
            if isinstance(f, dict) and isinstance(f.get("path"), str) \
                    and isinstance(f.get("orig_source"), str):
                self._src.setdefault(f["path"], f["orig_source"])
                by_base.setdefault(os.path.basename(f["path"]), []).append(f["path"])
                if f.get("line_numbers_unknown"):
                    self._unknown.add(f["path"])
        self._base = {b: ps[0] for b, ps in by_base.items() if len(set(ps)) == 1}
        self._lines: Dict[str, List[str]] = {}

    def _rows(self, file: str) -> List[str]:
        if file not in self._lines:
            src = self._src.get(file)
            if src is None and os.path.basename(file or "") in self._base:
                src = self._src[self._base[os.path.basename(file)]]
            self._lines[file] = ([" ".join(r.split()) for r in src.splitlines()]
                                 if src is not None else [])
        return self._lines[file]

    def __call__(self, file: str, line: int) -> Optional[str]:
        rows = self._rows(file)
        return rows[line - 1] if 1 <= line <= len(rows) else None

    def lines_unknown(self, file) -> bool:
        """Whether ``file`` names a file whose line-table numbers place no line."""
        if not isinstance(file, str):
            return False
        return file in self._unknown or self._base.get(os.path.basename(file)) in self._unknown

    def occurrence(self, file: str, line: int) -> int:
        rows = self._rows(file)
        if not 1 <= line <= len(rows):
            return 0
        return rows[:line - 1].count(rows[line - 1])


def _row_line(r: dict, texts: Optional[_Texts] = None) -> int:
    ln = r.get("src_line")
    if not isinstance(ln, int) or isinstance(ln, bool):
        # a raw line-table number names no line of a file whose line numbers are unknown
        ln = None if texts is not None and texts.lines_unknown(r.get("file")) else r.get("line")
    return ln if isinstance(ln, int) and not isinstance(ln, bool) else 0


def kernel_traffic(fn: dict, texts: Optional[_Texts] = None) -> dict:
    """One function's local traffic: the counts and every LDL/STL source line ``[file, line,
    ldl, stl, text, nth, dyn]``, most first (``nth``: earlier lines with the same text). Every
    line is kept so a diff never meets a cut. Empty ``split_insns`` means none, never fallback."""
    rows = fn.get("split_insns")
    if rows is None:
        rows = fn.get("orig_insns")
    rows = rows or []
    out = {"ldl": 0, "stl": 0, "ldl_bytes": 0, "stl_bytes": 0, "dyn": 0}
    lines: Dict[Tuple[str, int], List[int]] = {}
    for r in rows:
        got = local_op(r.get("sass")) if isinstance(r, dict) else None
        if not got:
            continue
        k = got[0].lower()
        out[k] += 1
        out[k + "_bytes"] += got[1]
        cell = lines.setdefault((str(r.get("file") or "?"), _row_line(r, texts)), [0, 0, 0])
        cell[0 if k == "ldl" else 1] += 1
        if local_dyn(r.get("sass")):
            out["dyn"] += 1
            cell[2] += 1

    def _txt(f, ln):
        return ((texts(f, ln) if texts and ln > 0 else None),
                (texts.occurrence(f, ln) if texts and ln > 0 else 0))
    ranked = sorted(lines.items(), key=lambda kv: (-(kv[1][0] + kv[1][1]),
                                                   kv[0][0], kv[0][1]))
    out["lines"] = [[f, ln, c[0], c[1], *_txt(f, ln), c[2]]
                    for (f, ln), c in ranked]
    out["line_count"] = len(lines)
    # per source line its live-register peak, from the build's liveness (sassflow, nvdisasm -plr)
    lc, scope = live_by_row(fn.get("flow"))
    if lc:
        peak: Dict[Tuple[str, int], int] = {}
        for pos, r in enumerate(rows):
            # instruction rows only: a label's position fallback would borrow a neighbour's
            if not isinstance(r, dict) or not (isinstance(r.get("sass"), str)
                                               and r["sass"].strip()):
                continue
            i = r.get("idx", pos)
            v = lc[i] if isinstance(i, int) and not isinstance(i, bool) \
                and 0 <= i < len(lc) else None
            if isinstance(v, int) and not isinstance(v, bool):
                key = (str(r.get("file") or "?"), _row_line(r, texts))
                if v > peak.get(key, -1):
                    peak[key] = v
        if peak:
            out["live_peak"] = max(peak.values())
            if scope != "gpr":
                out["live_regs"] = scope
                # [file, line, live, text, nth], highest first, every line
            out["live_lines"] = [[f, ln, v, *_txt(f, ln)] for (f, ln), v in
                                 sorted(peak.items(), key=lambda kv: (-kv[1], kv[0]))]
    return out


_GPR = re.compile(r"R\d+$")


def live_by_row(flow) -> Tuple[Optional[List[int]], Optional[str]]:
    """``(counts, scope)`` of occupied registers per flow row: ``"gpr"`` summed from per-register
    live intervals, ``"all"`` from ``live_counts`` (GPR + predicate + uniform) when the flow
    dropped intervals for size, ``(None, None)`` without liveness."""
    if not isinstance(flow, dict):
        return None, None
    lc = flow.get("live_counts")
    n = len(lc) if isinstance(lc, list) else 0
    iv = flow.get("live")
    if isinstance(iv, dict) and iv and n:
        diff = [0] * (n + 1)
        for name, runs in iv.items():
            if not (isinstance(name, str) and _GPR.match(name)):
                continue
            for run in runs or ():
                if isinstance(run, list) and len(run) == 2 \
                        and 0 <= run[0] <= run[1] < n:
                    diff[run[0]] += 1
                    diff[run[1] + 1] -= 1
        out, acc = [], 0
        for d in diff[:n]:
            acc += d
            out.append(acc)
        return out, "gpr"
    if n:
        return list(lc), "all"
    return None, None


def summarize(art: dict, cubin_path: Optional[str],
              res: Optional[dict] = None) -> Dict[str, dict]:
    return summarize_checked(art, cubin_path, res)[0]


def summarize_checked(art: dict, cubin_path: Optional[str],
                      res: Optional[dict] = None
                      ) -> Tuple[Dict[str, dict], Optional[str]]:
    """``{symbol: {registers, reg_cap, stack_bytes, local_bytes, ldl, stl, ldl_bytes, stl_bytes,
    kind, lines, line_count}}`` per function, plus why the resource numbers are unknown (or
    None). ``res`` is nvtools.resource_usage's map when already read."""
    funcs = art.get("functions") or {}
    why = None
    if res is None and cubin_path and os.path.isfile(cubin_path):
        from . import nvtools
        res, why = nvtools.resource_usage(cubin_path)
    caps: Dict[str, int] = {}
    if cubin_path and os.path.isfile(cubin_path):
        try:
            with open(cubin_path, "rb") as f:
                caps = reg_caps(f.read())
        except Exception:
            caps = {}
    texts = _Texts(art)
    out: Dict[str, dict] = {}
    for sym, fn in funcs.items():
        if not isinstance(fn, dict):
            continue
        t = kernel_traffic(fn, texts)
        r = (res or {}).get(sym) or {}
        t["registers"] = r.get("registers")
        t["local_bytes"] = r.get("local_bytes")
        t["stack_bytes"] = r.get("stack_bytes")
        t["reg_cap"] = caps.get(sym)
        if t["ldl"] or t["stl"]:
            has = ptx_has_local(art.get("ptx_source"), sym)
            t["kind"] = "spills" if has is False else "spills_or_arrays"
            arrays = ptx_local_arrays(art.get("ptx_source"), sym) if has else None
            if arrays is not None:
                t["arrays"] = arrays
                # The depot is sized before ptxas, the frame after (padding, slots replacing
                # storage), so sizes alone cannot tell arrays from spills: "arrays" only when every
                # LDL/STL is dynamically indexed or the frame is at most the depot rounded to 16 B.
                frame = t["stack_bytes"]
                every_dyn = t["dyn"] == t["ldl"] + t["stl"]
                fits = isinstance(frame, int) and \
                    frame <= -(-arrays["bytes"] // 16) * 16
                t["kind"] = "arrays" if every_dyn or fits else "local_memory"
        out[sym] = t
    return out, why


def _short_file(file: str) -> str:
    return file if len(file) <= FILE_MAX else "..." + file[-(FILE_MAX - 3):]


def _short_text(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX - 3] + "..."


def _line_row(ln: list) -> dict:
    row = {"file": _short_file(ln[0]), "line": ln[1], "ldl": ln[2], "stl": ln[3]}
    if len(ln) > 6 and ln[6]:
        row["dyn"] = ln[6]
    if _short_text(ln[4]):
        row["text"] = _short_text(ln[4])
    return row


def _live_row(ln: list) -> dict:
    row = {"file": _short_file(ln[0]), "line": ln[1], "live": ln[2]}
    if _short_text(ln[3]):
        row["text"] = _short_text(ln[3])
    return row


def _array_note(t: dict) -> Optional[str]:
    """One line for local memory that is the source's arrays: size and the first dynamic index."""
    a = t.get("arrays")
    if not a:
        return None
    note = f"local array(s): depot declared {a['bytes']} B"
    if isinstance(t.get("stack_bytes"), int):
        note += f"; frame {t['stack_bytes']} B"
    dl = next((ln for ln in t["lines"] if len(ln) > 6 and ln[6]), None)
    if dl is not None:
        note += f"; dynamic index at {_short_file(dl[0])}:{dl[1]}"
        if _short_text(dl[4]):
            note += f" (`{_short_text(dl[4])}`)"
    return note


def row_fields(summary: Dict[str, dict], symbols: List[str]) -> Dict[str, dict]:
    """Fields a reply's kernels row gains: ``reg_cap`` (below 255 only) and ``local_mem`` ("none",
    or counts, kind and top lines for the TOP_KERNELS busiest)."""
    busy = sorted((s for s in symbols if s in summary
                   and (summary[s]["ldl"] or summary[s]["stl"])),
                  key=lambda s: -(summary[s]["ldl"] + summary[s]["stl"]))
    with_lines = set(busy[:TOP_KERNELS])
    hot = sorted((s for s in symbols if isinstance((summary.get(s) or {}).get("live_peak"), int)),
                 key=lambda s: -summary[s]["live_peak"])
    with_live = set(hot[:TOP_KERNELS])
    out: Dict[str, dict] = {}
    for s in symbols:
        t = summary.get(s)
        if t is None:
            continue
        f: dict = {}
        if isinstance(t.get("reg_cap"), int) and t["reg_cap"] < 255:
            f["reg_cap"] = t["reg_cap"]
        if not (t["ldl"] or t["stl"]):
            f["local_mem"] = "none"
        else:
            lm = {k: t[k] for k in ("ldl", "stl", "ldl_bytes", "stl_bytes")}
            lm["kind"] = t.get("kind", "spills_or_arrays")
            if t.get("dyn"):
                lm["dyn"] = t["dyn"]
            if t.get("arrays"):
                lm["arrays"] = dict(t["arrays"])
            if s in with_lines:
                if t.get("arrays"):
                    lm["note"] = _array_note(t)
                lm["top"] = [_line_row(ln) for ln in t["lines"][:TOP_LINES]]
                if t["line_count"] > TOP_LINES:
                    lm["lines"] = t["line_count"]
            f["local_mem"] = lm
        if isinstance(t.get("live_peak"), int):
            f["live_peak"] = t["live_peak"]
            if t.get("live_regs"):
                f["live_regs"] = t["live_regs"]
            if s in with_live:
                f["live_top"] = [_live_row(ln) for ln in t["live_lines"][:LIVE_LINES]]
        out[s] = f
    return out


# -- comparison
_DELTA_KEYS = ("registers", "stack_bytes", "local_bytes", "ldl", "stl", "live_peak")


def _line_key(ln: list):
    """Match lines by text and occurrence (nth with nth), so an edit above is no change; else by number."""
    if ln[4]:
        return (ln[0], ln[4], ln[5] if len(ln) > 5 else 0)
    return (ln[0], ln[1])


def _by_key(lines) -> Dict[tuple, list]:
    return {_line_key(ln): ln for ln in lines or []}


def compare(a: Dict[str, dict], b: Dict[str, dict],
            names: Optional[Dict[str, str]] = None) -> List[dict]:
    """Kernels whose registers, frame, local memory or LDL/STL counts changed: ``{function, ...,
    lines}`` as b minus a, zero deltas left out; ``lines`` the TOP_LINES lines that moved most at
    b's number (a's when gone), omitted when a side's lines are unknown. Empty: no change."""
    names = names or {}
    out: List[dict] = []
    for sym in sorted(set(a) & set(b)):
        x, y = a[sym], b[sym]
        d = {}
        for k in _DELTA_KEYS:
            if isinstance(x.get(k), int) and isinstance(y.get(k), int) \
                    and y[k] != x[k]:
                d[k] = y[k] - x[k]
        if x.get("live_regs") != y.get("live_regs"):
            d.pop("live_peak", None)           # two counts of other things
        if not d:
            continue
        if "live_peak" in d and x.get("live_lines") is not None \
                and y.get("live_lines") is not None:
            d["live_lines"] = _live_moved(x["live_lines"], y["live_lines"])
        if x.get("lines") is None or y.get("lines") is None:
            out.append({"function": names.get(sym, sym), **d})
            continue
        xa, yb = _by_key(x.get("lines")), _by_key(y.get("lines"))
        moved = []
        for key in set(xa) | set(yb):
            lx, ly = xa.get(key), yb.get(key)
            dl = (ly[2] if ly else 0) - (lx[2] if lx else 0)
            ds = (ly[3] if ly else 0) - (lx[3] if lx else 0)
            if dl or ds:
                at = ly or lx
                row = {"file": _short_file(at[0]), "line": at[1], "ldl": dl, "stl": ds}
                if _short_text(at[4]):
                    row["text"] = _short_text(at[4])
                moved.append((-(abs(dl) + abs(ds)), at[0], at[1], row))
        moved.sort(key=lambda m: m[:3])
        out.append({"function": names.get(sym, sym), **d,
                    "lines": [m[3] for m in moved[:TOP_LINES]]})
    out.sort(key=lambda r: -sum(abs(r.get(k, 0)) for k in _DELTA_KEYS))
    return out


def _live_moved(xl: list, yl: list) -> List[dict]:
    """Lines holding either side's peak whose live count changed, biggest first (at most
    LIVE_LINES): ``{file, line, live, delta, text}``, matched like LDL/STL lines."""
    def key(ln):
        return _line_key([ln[0], ln[1], 0, 0, ln[3], ln[4]])
    xa, yb = {key(ln): ln for ln in xl}, {key(ln): ln for ln in yl}
    moved = []
    for k in dict.fromkeys([key(ln) for ln in yl[:LIVE_LINES]]
                           + [key(ln) for ln in xl[:LIVE_LINES]]):
        lx, ly = xa.get(k), yb.get(k)
        delta = (ly[2] if ly else 0) - (lx[2] if lx else 0)
        if delta:
            row = _live_row(ly or lx)
            row["delta"] = delta
            moved.append((-abs(delta), -row["live"], row))
    moved.sort(key=lambda m: m[:2])
    return [m[2] for m in moved[:LIVE_LINES]]


# -- the previous build's summary
_CACHE: "collections.OrderedDict[str, Dict[str, dict]]" = forksafe.fresh(collections.OrderedDict())
_CACHE_MAX = 64
_CACHE_LOCK = forksafe.fresh(threading.Lock())


def _forget_summaries():
    with _CACHE_LOCK:
        _CACHE.clear()


from . import items as _items
_items.on_forget_scope(lambda _data_dir: _forget_summaries())


def remember(version_id: Optional[str], summary: Dict[str, dict]) -> None:
    """Keep a version's summary for the next vs_previous (ids are content hashes)."""
    if not isinstance(version_id, str) or not version_id:
        return
    with _CACHE_LOCK:
        _CACHE[version_id] = summary
        _CACHE.move_to_end(version_id)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)


def version_summary(data_dir: str, version_id: str, *, kernel: Optional[str]
                    ) -> Tuple[Optional[Dict[str, dict]], Optional[str]]:
    """``(summary, why)`` of a stored version (``kernel``'s build of it) from memory, else its
    artifact and cubin. None: nothing to compare; ``why`` beside a summary: registers unknown
    (never kept)."""
    with _CACHE_LOCK:
        hit = _CACHE.get(version_id)
    if hit is not None:
        return hit, None
    from .versions import descriptor_of, resolve_snapshot, resource_path
    desc = descriptor_of(data_dir, version_id, kernel=kernel)
    path = resource_path(data_dir, desc, "artifact")
    if path is None:
        return None, f"version {version_id} has no artifact snapshot here"
    try:
        # the JSON's size, which the parse costs, measured also when it is stored gzip-encoded
        over = _items.payload_exceeds(path, PREV_ARTIFACT_MAX)
    except OSError:
        return None, f"version {version_id}'s artifact is missing"
    except ValueError:
        return None, f"version {version_id}'s artifact does not read back"
    if over:
        return None, (f"version {version_id}'s artifact is over {PREV_ARTIFACT_MAX >> 20} MB, "
                      "too big to read back on every build")
    _desc, art = resolve_snapshot(data_dir, version_id, kernel=kernel)
    if not isinstance(art, dict):
        return None, f"version {version_id}'s artifact does not read back"
    cub_path = resource_path(data_dir, desc, "cubin")
    summary, why = summarize_checked(art, cub_path)
    if why:
        return summary, f"version {version_id}'s resource numbers: {why}"
    remember(version_id, summary)
    return summary, None

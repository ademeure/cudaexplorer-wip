#!/usr/bin/env python3
"""Split-quality metrics for the sub-expression splitter: does each split line own SASS a reader would point at?"""
# The bar: a split line must match something you would point at in the SASS; fewer splits is not
# rewarded (deleting a line that owned instructions lowers ``sass_attributed_pct``). Each .cu is
# split with the repo's splitter, compiled (nvcc -lineinfo -cubin), disassembled (nvdisasm -gi)
# and joined on ``(basename(part.file), part.logical_line or part.out_line)``. ``owns``: the
# deepest inline frame is the line (the SASS pane's join, the headline); ``touches``: the line is
# anywhere in the inline chain (``zero_sass_chain`` counts lines unpointable even then). Dead
# helpers are excluded from the headline (``split_lines_dead_code``): no splitter change could
# fix them. Compile-only; SASS identity is ``tests/test_ci_verify_llmc.py``'s gate.
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lineinfo_split import clang_setup, cuda_shim, nvtools   # noqa: E402
from lineinfo_split.splitter import (                        # noqa: E402
    FUNC_KINDS, is_device_fn, walk_in_files, safe_kind, split_source)

SCHEMA = "splitq@1"

_BUCKETS: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4),
    ("5-8", 5, 8), ("9+", 9, None),
)
# the optional file is part of the answer: `#line` names the file domain it counts in
_LINE_DIRECTIVE = re.compile(
    rb'^\s*#\s*line\s+(\d+)(?:\s+"([^"]*)")?'
    rb'|^\s*#\s+(\d+)(?:\s+"([^"]*)")?(?:\s|$)')
_BUILTIN_READ = re.compile(r'^(threadIdx|blockIdx|blockDim|gridDim)\.[xyz]$')

# why a split line owns no SASS
_REASONS = ("inlined_call", "inlined_other", "builtin_read",
            "bare_read_hoist", "folded")


def _reason(part: dict, n_touch: int) -> str:
    """Classify one zero-owning split line (order matters)."""
    # inlined_* first: a chain reaching instructions means the work attributes deeper. Shapes
    # are structural: forwarder op == callee (whole-call temp), op == text (bare-read hoist),
    # unary plus op '+'.
    text = part["text"]
    op = part.get("op") or ""
    fwd = part.get("_fwd")
    call_like = fwd and op not in ("", "+") and op != text
    if n_touch > 0:
        return "inlined_call" if call_like else "inlined_other"
    if _BUILTIN_READ.match(text):
        return "builtin_read"
    if fwd and op == text and text.isidentifier():
        return "bare_read_hoist"
    return "folded"


def _bucket(n: int) -> str:
    for name, lo, hi in _BUCKETS:
        if n >= lo and (hi is None or n <= hi):
            return name
    return "9+"


def _key(part: dict, default_file: str) -> Tuple[str, int]:
    """The SASS-to-part join key, as pipeline.py's ``line_to_part`` (``logical_line`` is the
    ``#line`` value the line table reports)."""
    return (os.path.basename(part.get("file") or default_file),
            part.get("logical_line") or part["out_line"])


# split-source geometry: #line simulation + device-function extents
def _logical_to_physical(split_src: bytes, default_file: str = ""
                         ) -> Dict[Tuple[str, int], List[int]]:
    """Map each (file, logical line) to its physical lines, by the preprocessor's rule (``#line
    N`` sets the following line). The file is part of the key: two blocks reset to 10 in
    different files must not alias. ``default_file`` is the domain before any ``#line``."""
    out: Dict[Tuple[str, int], List[int]] = {}
    logical = 1
    dom = os.path.basename(default_file)
    for phys, raw in enumerate(split_src.split(b"\n"), start=1):
        m = _LINE_DIRECTIVE.match(raw)
        if m:
            logical = int(m.group(1) or m.group(3))
            fn = m.group(2) or m.group(4)
            if fn:
                dom = os.path.basename(fn.decode("utf-8", "replace"))
            continue
        out.setdefault((dom, logical), []).append(phys)
        logical += 1
    return out


def _device_fn_extents(split_path: str, split_src: bytes, arch_num: int,
                       includes: List[str], parse_mode: str
                       ) -> List[Tuple[int, int, str]]:
    """``(start_line, end_line, name)`` per device function of the split file (physical lines),
    by the splitter's own predicates and pruned walk."""
    mode = clang_setup.resolve_parse_mode(parse_mode)
    args = (clang_setup.cuda_clang_args(arch_num, includes) if mode == "cuda"
            else cuda_shim.clang_args(includes, arch_num))
    index = clang_setup.get_index()
    tu = index.parse(split_path, args=args,
                     unsaved_files=[(split_path, split_src)])
    abspath = os.path.realpath(split_path)
    fns: List[Tuple[int, int, str]] = []
    seen = set()
    for cur in walk_in_files(tu, abspath.__eq__, {}):
        if (safe_kind(cur) in FUNC_KINDS and cur.is_definition()
                and is_device_fn(cur)):
            f = cur.extent.start.file
            try:
                if f is None or os.path.realpath(f.name) != abspath:
                    continue
            except Exception:                       # noqa: BLE001
                continue
            span = (cur.extent.start.line, cur.extent.end.line)
            if span in seen:
                continue
            seen.add(span)
            fns.append((span[0], span[1], cur.spelling or "?"))
    fns.sort()
    return fns


class _Regions:
    """Innermost-device-function lookup by physical line."""

    def __init__(self, fns: List[Tuple[int, int, str]]):
        self.fns = fns
        self.starts = [f[0] for f in fns]

    def at(self, line: int) -> Optional[int]:
        best = None
        i = bisect_right(self.starts, line) - 1
        while i >= 0:
            s, e, _ = self.fns[i]
            if s <= line <= e:
                if best is None or (self.fns[i][1] - self.fns[i][0] <
                                    self.fns[best][1] - self.fns[best][0]):
                    best = i
            i -= 1
        return best


# measurement
def split_one(path: str, workdir: str, arch: str, includes: List[str],
              parse_mode: str, split_builtin_reads: bool) -> dict:
    """Split ``path`` and fill in the source-side metrics. The output keeps the original
    basename (in a per-file subdir), or the join would silently score every line zero."""
    name = os.path.basename(path)
    rec: dict = {"file": os.path.abspath(path), "name": name, "arch": arch}
    outdir = os.path.join(workdir, os.path.splitext(name)[0])
    os.makedirs(outdir, exist_ok=True)
    out_cu = os.path.join(outdir, name)
    rec["split_path"] = out_cu

    with open(path, "r", errors="replace") as f:
        src_lines = f.read().splitlines()
    rec["source_lines"] = len(src_lines)
    rec["source_lines_nonblank"] = sum(1 for L in src_lines if L.strip())

    arch_num = int("".join(c for c in arch if c.isdigit())) * 10  # sm_89 -> 890
    try:
        res = split_source(path, output_path=out_cu, arch=arch_num,
                           extra_includes=includes or None,
                           parse_mode=parse_mode,
                           split_builtin_reads=split_builtin_reads)
    except Exception as e:                       # noqa: BLE001 — record, don't die
        rec["error"] = f"split: {type(e).__name__}: {e}"
        return rec

    split_bytes = res.output_src.encode("utf-8", "replace")
    rec["parse_mode"] = res.parse_mode
    rec["stmts_transformed"] = res.stmts_transformed
    rec["stmts_skipped"] = res.stmts_skipped
    rec["stmts_tracked"] = res.stmts_tracked
    rec["split_output_lines"] = len(split_bytes.split(b"\n"))
    # Part.fwd is split-time only; the zero-owner classification needs it
    rec["_parts"] = [dict(p.to_dict(), _fwd=p.fwd) for p in res.parts]
    try:
        fns = _device_fn_extents(out_cu, split_bytes, arch_num,
                                 includes, parse_mode)
    except Exception:                            # noqa: BLE001
        fns = []                                 # no regions => nothing excluded
    rec["_regions"] = fns
    rec["_l2p"] = _logical_to_physical(split_bytes, rec["name"])
    rec["_out"] = split_bytes.decode("utf-8", "replace").split("\n")
    return rec


def measure_sass(rec: dict, includes: List[str], opt: str = "-O3") -> dict:
    """Compile the split source, disassemble with ``-gi``, join to the parts."""
    if "error" in rec:
        return rec
    parts: List[dict] = rec.pop("_parts")
    regions = _Regions(rec.pop("_regions"))
    l2p: Dict[int, List[int]] = rec.pop("_l2p")
    out_lines: List[str] = rec.pop("_out")
    name = rec["name"]
    out_cu = rec["split_path"]
    cubin = os.path.splitext(out_cu)[0] + ".cubin"

    extra: List[str] = []
    for d in includes:
        extra += ["-I", d]
    # the scratch copy must see the original's neighbouring headers
    extra += ["-I", os.path.dirname(os.path.abspath(rec["file"]))]

    cp = nvtools.compile_cubin(out_cu, cubin, arch=rec["arch"],
                               lineinfo=True, opt=opt, extra=extra)
    if cp.returncode != 0:
        tail = [L for L in (cp.stderr or "").strip().splitlines() if L.strip()]
        rec["error"] = "nvcc: " + (tail[-1] if tail else "failed")
        return rec
    try:
        insns = nvtools.disasm(cubin, inline_info=True)
    except Exception as e:                       # noqa: BLE001
        rec["error"] = f"nvdisasm: {type(e).__name__}: {e}"
        return rec

    own: Counter = Counter()
    touch: Counter = Counter()
    n_insn = in_file = touch_file = 0
    for i in insns:
        if i.idx < 0:                            # label record
            continue
        n_insn += 1
        chain = i.chain or ([(i.file, i.line)] if i.file and i.line else [])
        if not chain:
            continue
        own[chain[0]] += 1
        if chain[0][0] == name:
            in_file += 1
        seen = set()
        for fr in chain:
            if fr in seen:
                continue
            seen.add(fr)
            touch[fr] += 1
        if any(f == name for f, _ in chain):
            touch_file += 1
    rec["sass_insns_total"] = n_insn
    rec["sass_insns_in_file"] = in_file
    rec["sass_insns_touching_file"] = touch_file

    # a device function no inline frame touches was never instantiated
    live_fn = [False] * len(regions.fns)
    for (f, L), n in touch.items():
        if not n:
            continue
        # (file, logical), see _logical_to_physical
        for phys in l2p.get((f, L), ()):
            r = regions.at(phys)
            if r is not None:
                live_fn[r] = True

    # split lines: those with a temporary, deduped by join key (one physical line scores once)
    temp_parts = [p for p in parts if p.get("temp") and not p.get("probe")]
    rec["temps"] = len(temp_parts)
    nb = max(1, rec["source_lines_nonblank"])
    rec["temps_per_nonblank_line"] = round(len(temp_parts) / nb, 3)

    lines: Dict[Tuple[str, int], dict] = {}
    for p in temp_parts:
        k = _key(p, name)
        e = lines.setdefault(k, {"phys": p["out_line"], "temp": p["temp"],
                                 "op": p.get("op", ""), "_fwd": p.get("_fwd"),
                                 "text": " ".join((p.get("text") or "").split())[:72],
                                 "src_line": p["start_line"]})
        e["phys"] = min(e["phys"], p["out_line"])

    hist: Counter = Counter()
    hist_chain: Counter = Counter()
    reasons: Counter = Counter()
    zero: List[dict] = []
    zero_chain = 0
    dead = 0
    attributed = 0
    dead_fns: Counter = Counter()
    for k, e in sorted(lines.items()):
        r = regions.at(e["phys"])
        if r is not None and not live_fn[r]:
            dead += 1
            dead_fns[regions.fns[r][2]] += 1
            continue
        n_own = own.get(k, 0)
        n_touch = touch.get(k, 0)
        attributed += n_own
        hist[_bucket(n_own)] += 1
        hist_chain[_bucket(n_touch)] += 1
        if n_own == 0:
            why = _reason(e, n_touch)
            reasons[why] += 1
            zero.append({"line": k[1], "src_line": e["src_line"],
                         "temp": e["temp"], "op": e["op"],
                         "text": e["text"], "chain_insns": n_touch,
                         "reason": why})
        if n_touch == 0:
            zero_chain += 1

    n_all = len(lines)
    n_live = n_all - dead
    rec["split_lines"] = n_all
    rec["split_lines_dead_code"] = dead
    rec["split_lines_live"] = n_live
    rec["dead_functions"] = [{"name": f, "split_lines": c}
                             for f, c in dead_fns.most_common(12)]
    rec["zero_sass"] = len(zero)
    rec["zero_sass_pct"] = round(100.0 * len(zero) / n_live, 1) if n_live else 0.0
    rec["zero_sass_chain"] = zero_chain
    rec["zero_sass_chain_pct"] = (round(100.0 * zero_chain / n_live, 1)
                                  if n_live else 0.0)
    rec["insns_on_split_lines"] = attributed
    rec["insns_per_split_line"] = round(attributed / n_live, 2) if n_live else 0.0
    rec["sass_attributed_pct"] = (round(100.0 * attributed / in_file, 1)
                                  if in_file else 0.0)
    rec["histogram"] = {b: hist.get(b, 0) for b, _, _ in _BUCKETS}
    rec["histogram_chain"] = {b: hist_chain.get(b, 0) for b, _, _ in _BUCKETS}
    rec["zero_reasons"] = {w: reasons.get(w, 0) for w in _REASONS}
    rec["zero_examples"] = sorted(zero, key=lambda z: z["src_line"])[:24]

    # clause lines: loop cond / incr clauses broken onto their own line (no temporary, still a
    # line to read); one still holding the loop keyword was not broken out
    temp_phys = {p["out_line"] for p in temp_parts}
    clause: Dict[int, dict] = {}
    for p in parts:
        # a clause is a condition part or an op-less, temp-less part (the increment)
        if p.get("temp") or p.get("probe") \
                or not (p.get("cond") or (p.get("op") or "") == ""):
            continue
        ol = p["out_line"]
        if ol in temp_phys or ol in clause:
            continue
        txt = out_lines[ol - 1] if 0 < ol <= len(out_lines) else ""
        if any(kw in txt for kw in ("for (", "for(", "while (", "while(",
                                    "if (", "if(", "switch (", "switch(")):
            continue
        # an op-less non-condition part counts only with the broken-out clause shape
        if not p.get("cond") and not txt.rstrip().endswith(") {"):
            continue
        clause[ol] = {"key": _key(p, name), "cond": bool(p.get("cond")),
                      "text": txt.strip()[:72]}
    c_zero = c_dead = c_insns = 0
    for ol, e in clause.items():
        r = regions.at(ol)
        if r is not None and not live_fn[r]:
            c_dead += 1
            continue
        n_own = own.get(e["key"], 0)
        c_insns += n_own
        if n_own == 0:
            c_zero += 1
    rec["clause_lines"] = len(clause) - c_dead
    rec["clause_lines_zero_sass"] = c_zero
    rec["insns_on_clause_lines"] = c_insns

    per_src: Counter = Counter(p["start_line"] for p in temp_parts)
    rec["max_temps_on_one_source_line"] = max(per_src.values()) if per_src else 0
    rec["worst_source_lines"] = [{"src_line": L, "temps": c}
                                 for L, c in per_src.most_common(8)]
    return rec


def run(paths: List[str], arch: str, arch_for: Dict[str, str],
        includes: List[str], parse_mode: str, split_builtin_reads: bool,
        jobs: int, workdir: str) -> dict:
    # libclang is not thread-safe: split serially, then fan out compile and disasm
    recs = [split_one(p, workdir, arch_for.get(os.path.basename(p), arch),
                      includes, parse_mode, split_builtin_reads)
            for p in paths]
    if jobs > 1 and len(recs) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            recs = list(ex.map(lambda r: measure_sass(r, includes), recs))
    else:
        recs = [measure_sass(r, includes) for r in recs]

    ok = [r for r in recs if "error" not in r]
    S = lambda k: sum(r[k] for r in ok)          # noqa: E731
    tot = {
        "files": len(recs), "files_ok": len(ok),
        "files_error": len(recs) - len(ok),
        "source_lines": S("source_lines"),
        "source_lines_nonblank": S("source_lines_nonblank"),
        "split_output_lines": S("split_output_lines"),
        "temps": S("temps"),
        "clause_lines": S("clause_lines"),
        "clause_lines_zero_sass": S("clause_lines_zero_sass"),
        "insns_on_clause_lines": S("insns_on_clause_lines"),
        "split_lines": S("split_lines"),
        "split_lines_dead_code": S("split_lines_dead_code"),
        "split_lines_live": S("split_lines_live"),
        "zero_sass": S("zero_sass"),
        "zero_sass_chain": S("zero_sass_chain"),
        "insns_on_split_lines": S("insns_on_split_lines"),
        "sass_insns_in_file": S("sass_insns_in_file"),
        "sass_insns_total": S("sass_insns_total"),
        "max_temps_on_one_source_line": max(
            [r["max_temps_on_one_source_line"] for r in ok] or [0]),
    }
    live = tot["split_lines_live"]
    tot["zero_sass_pct"] = round(100.0 * tot["zero_sass"] / live, 1) if live else 0.0
    tot["zero_sass_chain_pct"] = (round(100.0 * tot["zero_sass_chain"] / live, 1)
                                  if live else 0.0)
    tot["temps_per_nonblank_line"] = (
        round(tot["temps"] / tot["source_lines_nonblank"], 3)
        if tot["source_lines_nonblank"] else 0.0)
    tot["insns_per_split_line"] = (
        round(tot["insns_on_split_lines"] / live, 2) if live else 0.0)
    tot["sass_attributed_pct"] = (
        round(100.0 * tot["insns_on_split_lines"] / tot["sass_insns_in_file"], 1)
        if tot["sass_insns_in_file"] else 0.0)
    tot["line_inflation"] = (round(tot["split_output_lines"] / tot["source_lines"], 3)
                             if tot["source_lines"] else 0.0)
    for hk in ("histogram", "histogram_chain"):
        h: Counter = Counter()
        for r in ok:
            for b, c in r[hk].items():
                h[b] += c
        tot[hk] = {b: h.get(b, 0) for b, _, _ in _BUCKETS}
    rz: Counter = Counter()
    for r in ok:
        for w, c in r["zero_reasons"].items():
            rz[w] += c
    tot["zero_reasons"] = {w: rz.get(w, 0) for w in _REASONS}

    for r in recs:
        for k in ("_parts", "_regions", "_l2p", "_out"):
            r.pop(k, None)
    return {"schema": SCHEMA, "arch": arch, "parse_mode": parse_mode,
            "split_builtin_reads": split_builtin_reads,
            "files": recs, "totals": tot}


# reporting
_HDR = (f"{'name':<24}{'live':>6}{'dead':>6}{'temps':>6}{'t/ln':>6}"
        f"{'zero':>6}{'zero%':>7}{'chain0':>7}{'ins/ln':>7}{'attr%':>7}"
        f"{'claus':>6}{'cl0':>5}")


def _row(name: str, r: dict, out) -> None:
    print(f"{name:<24}{r['split_lines_live']:>6}"
          f"{r['split_lines_dead_code']:>6}{r['temps']:>6}"
          f"{r['temps_per_nonblank_line']:>6.2f}{r['zero_sass']:>6}"
          f"{r['zero_sass_pct']:>7.1f}{r['zero_sass_chain']:>7}"
          f"{r['insns_per_split_line']:>7.2f}{r['sass_attributed_pct']:>7.1f}"
          f"{r['clause_lines']:>6}{r['clause_lines_zero_sass']:>5}", file=out)


def human(report: dict, out=sys.stdout) -> None:
    print(_HDR, file=out)
    print("-" * len(_HDR), file=out)
    for r in report["files"]:
        if "error" in r:
            print(f"{r['name']:<24}  ERROR  {r['error'][:80]}", file=out)
            continue
        _row(r["name"], r, out)
    t = report["totals"]
    print("-" * len(_HDR), file=out)
    _row("TOTAL", t, out)
    print(file=out)
    print("instructions per live split line (deepest frame): " +
          "  ".join(f"{b}={t['histogram'][b]}" for b, _, _ in _BUCKETS),
          file=out)
    print("                     (whole inline chain): " +
          "  ".join(f"{b}={t['histogram_chain'][b]}" for b, _, _ in _BUCKETS),
          file=out)
    print("why the zero-SASS lines own nothing: " +
          "  ".join(f"{w}={t['zero_reasons'][w]}" for w in _REASONS), file=out)
    print(f"loop-header clause lines: {t['clause_lines']} "
          f"({t['clause_lines_zero_sass']} own zero SASS, "
          f"{t['insns_on_clause_lines']} instructions on the rest)", file=out)
    print(f"HEADLINE: {t['zero_sass']}/{t['split_lines_live']} live split "
          f"lines ({t['zero_sass_pct']}%) own ZERO SASS instructions; "
          f"{t['zero_sass_chain']} ({t['zero_sass_chain_pct']}%) are "
          f"unpointable even through the inline chain.", file=out)
    print(f"          {t['split_lines_dead_code']} further split lines sit in "
          f"device functions the compiler never emitted (excluded).", file=out)
    if t["files_error"]:
        print(f"({t['files_error']} file(s) errored — see table)", file=out)


def compare(before: dict, after: dict, out=sys.stdout) -> None:
    ba = {r["name"]: r for r in before["files"]}
    aa = {r["name"]: r for r in after["files"]}
    hdr = (f"{'name':<24}{'live split':>17}{'temps':>17}{'zero-SASS':>17}"
           f"{'zero%':>21}{'ins/split-line':>21}")
    print(hdr, file=out)
    print("-" * len(hdr), file=out)
    for n in sorted(set(ba) | set(aa)):
        b, a = ba.get(n), aa.get(n)
        if not b or not a or "error" in b or "error" in a:
            print(f"{n:<24}  (missing or errored on one side)", file=out)
            continue

        def cell(k, fmt="d"):
            bv, av = b[k], a[k]
            if fmt == "d":
                return f"{bv}->{av}({av - bv:+d})"
            return f"{bv:.2f}->{av:.2f}({av - bv:+.2f})"

        print(f"{n:<24}{cell('split_lines_live'):>17}{cell('temps'):>17}"
              f"{cell('zero_sass'):>17}{cell('zero_sass_pct', 'f'):>21}"
              f"{cell('insns_per_split_line', 'f'):>21}", file=out)
    tb, ta = before["totals"], after["totals"]
    print("-" * len(hdr), file=out)
    for k, label, lower_better in (
            ("split_lines_live", "live split lines", None),
            ("temps", "temporaries", None),
            ("temps_per_nonblank_line", "temps / nonblank source line", True),
            ("max_temps_on_one_source_line", "worst single source line", True),
            ("zero_sass", "ZERO-SASS split lines", True),
            ("zero_sass_pct", "ZERO-SASS %  <<< HEADLINE", True),
            ("zero_sass_chain", "unpointable even via inline chain", True),
            ("insns_per_split_line", "instructions / split line", False),
            ("sass_attributed_pct", "SASS attributed to split lines %", False),
            ("clause_lines", "loop-header clause lines", True),
            ("clause_lines_zero_sass", "  ...of those, owning zero SASS", True),
            ("line_inflation", "split lines / source lines", True),
            ("split_lines_dead_code", "dead-code split lines (excluded)", None),
    ):
        bv, av = tb.get(k, 0), ta.get(k, 0)
        tag = ""
        if lower_better is not None and av != bv:
            tag = "  BETTER" if ((av < bv) == lower_better) else "  WORSE"
        print(f"{label:<38} {bv:>10} -> {av:>10}  ({av - bv:+.4g}){tag}",
              file=out)
    print("\nwhy the zero-SASS lines own nothing", file=out)
    for w in _REASONS:
        bv, av = tb["zero_reasons"][w], ta["zero_reasons"][w]
        print(f"  {w:<18}{bv:>8} -> {av:<8}({av - bv:+d})", file=out)
    print("\nhistogram, instructions per live split line", file=out)
    print(f"  {'bucket':<7}{'deepest frame':>22}{'inline chain':>22}", file=out)
    for bname, _, _ in _BUCKETS:
        print(f"  {bname:<7}"
              f"{tb['histogram'][bname]:>10} -> {ta['histogram'][bname]:<9}"
              f"{tb['histogram_chain'][bname]:>10} -> "
              f"{ta['histogram_chain'][bname]:<9}", file=out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="splitq", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help=".cu files to measure")
    ap.add_argument("--arch", default="sm_89", help="default nvcc arch")
    ap.add_argument("--arch-for", action="append", default=[],
                    metavar="BASENAME=ARCH",
                    help="per-file arch override, repeatable")
    ap.add_argument("--include", "-I", action="append", default=[],
                    metavar="DIR", help="extra include dir, repeatable")
    ap.add_argument("--parse-mode", default="shim",
                    choices=("shim", "cuda", "auto"),
                    help="libclang parse mode (default shim, as the ci_verify gate)")
    ap.add_argument("--split-builtin-reads", action="store_true",
                    help="measure with the builtin-read split experiment ON "
                         "(serve/recompile.py forces it; see docs/FINDINGS.md section 4)")
    ap.add_argument("--jobs", type=int, default=4,
                    help="parallel compile+disasm jobs (default 4)")
    ap.add_argument("--json", metavar="OUT", help="write the JSON report here")
    ap.add_argument("--work", metavar="DIR",
                    help="scratch dir for split sources + cubins "
                         "(default: a temp dir, removed on exit)")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"),
                    help="print the delta between two JSON reports and exit")
    args = ap.parse_args(argv)

    if args.compare:
        with open(args.compare[0]) as f:
            b = json.load(f)
        with open(args.compare[1]) as f:
            a = json.load(f)
        compare(b, a)
        return 0

    if not args.files:
        ap.error("no input files (or use --compare)")

    arch_for: Dict[str, str] = {}
    for spec in args.arch_for:
        if "=" not in spec:
            ap.error(f"--arch-for wants BASENAME=ARCH, got {spec!r}")
        k, v = spec.split("=", 1)
        arch_for[k] = v

    tmp = args.work or tempfile.mkdtemp(prefix="splitq_")
    os.makedirs(tmp, exist_ok=True)
    try:
        rep = run(args.files, args.arch, arch_for, args.include,
                  args.parse_mode, args.split_builtin_reads, args.jobs, tmp)
    finally:
        if not args.work:
            shutil.rmtree(tmp, ignore_errors=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
        print(f"[splitq] wrote {args.json}", file=sys.stderr)
    human(rep)
    return 1 if rep["totals"]["files_error"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""NCU per-instruction source counters -> the ``kernelscope/ncu_source@1``
sidecar (docs/NCU_SOURCE.md), parsed from ``ncu --import R.ncu-rep --page
source --csv`` (no GPU).

Rows join by address offset, and the join is proved: every offset must land on
the profiled cubin's instruction with the same guard and opcode, or the page
refuses ``ncu_source_mismatch``, since a shifted guess would put every stall on
its neighbour as plausibly as the truth.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from ..statkey import stat_key

SCHEMA = "kernelscope/ncu_source@1"
# bump to re-derive stored pages
PARSER_VERSION = 1
SOURCE_SECTION = "SourceCounters"
# NCU's per-instruction metrics (SourceCounters' own), which a profile in mode 'metrics' may name to fill the page
# without the whole section: instruction counts, branch divergence and memory accesses. On the SASS megakernel
# the whole section hangs, while inst_executed, thread_inst_executed and the memory group each finish.
SOURCE_METRICS = frozenset({
    "inst_executed", "thread_inst_executed", "thread_inst_executed_true", "smsp__branch_targets_threads_divergent",
    "memory_type", "memory_access_type", "memory_access_size_type", "memory_l1_tag_requests_global",
    "memory_l1_wavefronts_shared", "memory_l1_wavefronts_shared_ideal", "memory_l2_theoretical_sectors_global",
    "memory_l2_theoretical_sectors_global_ideal", "memory_l2_theoretical_sectors_local"})
INSN_BYTES = 16
EXPORT_TIMEOUT_S = 120.0
TOP_ROWS = 12


class NcuSourceError(Exception):

    def __init__(self, code: str, message: str, *, hint: Optional[str] = None,
                 detail: Optional[dict] = None):
        super().__init__(message)
        self.code = code
        self.hint = hint
        self.detail = detail or {}

    def as_dict(self) -> dict:
        out = {"ok": False, "code": self.code, "error": str(self)}
        if self.hint:
            out["hint"] = self.hint
        if self.detail:
            out["detail"] = self.detail
        return out


_NCU_HINT = ("install Nsight Compute on the serve host (it ships with the CUDA "
             "toolkit) or point NCU at the binary, e.g. NCU=/usr/local/cuda/bin/ncu")


UNAVAILABLE_ENV = "KSCOPE_NCU_UNAVAILABLE"


def unavailable_reason() -> Optional[str]:
    """The deployment's reason there is no ncu here, or None."""
    why = (os.environ.get(UNAVAILABLE_ENV) or "").strip()
    return why[:1000] or None


def ncu_caps() -> dict:
    """The /api/status ``ncu_source`` block; runs no ncu."""
    try:
        resolve_ncu()
    except NcuSourceError as e:
        return {"available": False, "code": e.code, "why": str(e)}
    return {"available": True, "why": ""}


def resolve_ncu() -> str:
    """The host ``ncu`` or a refusal; an explicit ``NCU`` never falls through to another ncu."""
    why = unavailable_reason()
    if why:
        raise NcuSourceError(
            "ncu_unavailable", why,
            hint="the profile's numbers are kept; its per-instruction page needs a "
                 "deployment with Nsight Compute")
    env = os.environ.get("NCU")
    if env:
        if os.path.isfile(env) and os.access(env, os.X_OK):
            return env
        raise NcuSourceError(
            "ncu_missing", f"NCU={env!r} is not an executable file",
            hint="fix or unset NCU")
    cuda_bin = os.environ.get("CUDA_BIN", "/usr/local/cuda/bin")
    cand = os.path.join(cuda_bin, "ncu")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = shutil.which("ncu")
    if found:
        return found
    raise NcuSourceError(
        "ncu_missing",
        "Nsight Compute (ncu) is not installed on the serve host, so the "
        "report's per-instruction page cannot be read", hint=_NCU_HINT)


_VERSION_CACHE: Dict[tuple, str] = {}         # (ncu, its stat key) -> version


def ncu_version(ncu: str) -> Optional[str]:
    """``2026.3.0.0`` for the host ncu, or None when it will not say."""
    key = (ncu, stat_key(shutil.which(ncu) or ncu))
    if key in _VERSION_CACHE:
        return _VERSION_CACHE[key]
    ver = None
    try:
        out = subprocess.run([ncu, "--version"], capture_output=True,
                             text=True, timeout=30).stdout
        m = re.search(r"Version\s+(\S+)", out)
        ver = m.group(1) if m else None
    except (OSError, subprocess.SubprocessError):
        ver = None
    if ver is not None and key[1] is not None:
        _VERSION_CACHE[key] = ver
    return ver


def export_source_csv(report_path: str, *, ncu: Optional[str] = None,
                      timeout_s: float = EXPORT_TIMEOUT_S) -> str:
    """The report's SASS source page as CSV (mangled kernel names, so the function check is an equality)."""
    ncu = ncu or resolve_ncu()
    cmd = [ncu, "--import", report_path, "--page", "source", "--csv",
           "--print-source", "sass", "--print-kernel-base", "mangled"]
    try:
        # ncu copies its stock section files into $HOME and, when it cannot write there (an op's tool
        # sandbox writes only its own kernel), prints "Set the HOME environment variable to a writable
        # directory." on stdout ahead of the CSV. An import needs no sections, so NVIDIA's switch turns
        # the copy off (else a fresh HOME still warns of missing sections).
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                             env={**os.environ, "NV_COMPUTE_PROFILER_DISABLE_STOCK_FILE_DEPLOYMENT": "1"})
    except subprocess.TimeoutExpired:
        raise NcuSourceError(
            "ncu_import_timeout",
            f"ncu --import did not finish in {timeout_s:g} s",
            hint="the report may be damaged; open it in Nsight Compute")
    except OSError as e:
        raise NcuSourceError("ncu_missing", f"could not run {ncu}: {e}",
                             hint=_NCU_HINT)
    if out.returncode != 0 or not out.stdout.strip():
        tail = (out.stderr or out.stdout or "").strip()[-600:]
        # the toolkit's ncu wrapper's own words when it finds no Nsight Compute, or no ncu in the version
        # it picked; a report's own "not found" (a section, a file) is not a missing install
        missing = ("Nsight Compute is not installed" in tail or "nsight-compute directory is not found" in tail
                   or "/ncu not found" in tail)
        raise NcuSourceError(
            "ncu_import_failed",
            f"ncu --import --page source failed (rc={out.returncode}): "
            f"{tail or 'no output'}",
            hint=(_NCU_HINT if missing else
                  "a report written by a NEWER ncu than the serve host's "
                  "cannot be read here: update Nsight Compute on the host"),
            detail={"returncode": out.returncode})
    return out.stdout


# unknown columns stay named in ncu.columns but are not row fields
_COUNT_COLS = {
    "Warp Stall Sampling (All Samples)": "samples",
    "Warp Stall Sampling (Not-issued Samples)": "not_issued",
    "Instructions Executed": "executed",
    "Thread Instructions Executed": "threads",
    "Predicated-On Thread Instructions Executed": "pred_on",
    "Divergent Branches": "divergent",
}
_MEM_COLS = {
    "L1 Tag Requests Global": "l1_tag_requests",
    "L1 Conflicts Shared N-Way": "smem_conflict_ways",
    "L2 Theoretical Sectors Global": "l2_sectors",
    "L2 Theoretical Sectors Global Ideal": "l2_sectors_ideal",
    "L2 Theoretical Sectors Global Excessive": "l2_sectors_excessive",
}
_MEM_TEXT_COLS = {
    "Address Space": "space",
    "Access Operation": "access",
    "Access Size": "size",
}
_STALL_RE = re.compile(r"^stall_([a-z0-9_]+?)(?: \(Not Issued\))?$")
# NCU spells it stall_sleep and stall_sleeping
_REASON_ALIASES = {"sleeping": "sleep"}
_GUARD_RE = re.compile(r"^\s*(@!?U?P(?:T|\d+))?\s*([^\s,]+)")
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")


def reason_key(label: str) -> Optional[Tuple[str, bool]]:
    """``("long_sb", False)`` for ``stall_long_sb``, True for its Not Issued twin, None otherwise."""
    m = _STALL_RE.match(label.strip())
    if not m:
        return None
    key = _REASON_ALIASES.get(m.group(1), m.group(1))
    return key, label.strip().endswith("(Not Issued)")


def opcode_of(text: str) -> Tuple[str, str]:
    """``(guard, opcode)``; operands differ (``.reuse``, absolute branch targets)."""
    m = _GUARD_RE.match(text or "")
    if not m:
        return "", (text or "").strip()
    return m.group(1) or "", m.group(2)


def _num(raw: str, what: str):
    """A CSV cell as int, float or None; anything else refuses (unreadable is not zero)."""
    s = (raw or "").strip()
    if s in ("", "-", "n/a", "N/A"):
        return None
    try:
        v = float(s.replace(",", "")) if ("," in s and s.count(",") * 4 <= len(s)) \
            else float(s)
    except ValueError:
        v = None
    # nonfinite counts fit neither JSON nor stall sums
    if v is None or not math.isfinite(v):
        raise NcuSourceError(
            "ncu_source_parse", f"column {what!r} holds {raw!r}, not a number",
            hint="the page's format changed; update the parser "
                 "(serve/ncu_source.py)")
    return int(v) if v.is_integer() else v


def parse_source_csv(text: str) -> List[dict]:
    """``--page source --csv`` -> ``{kernel_name, columns, rows}`` per kernel
    block; width mismatches or stray text refuse."""
    kernels: List[dict] = []
    cur = None
    header: Optional[List[str]] = None
    reader = csv.reader(io.StringIO(text))
    for lineno, rec in enumerate(reader, 1):
        if not rec or not any(c.strip() for c in rec):
            continue
        # A trailing comma adds an empty cell (the Kernel Name line ends in one), but a row's last column may be
        # empty too (NCU 2026.2 leaves memory_type empty for UTMALDG on the B200), so a row keeps the header's width.
        width = len(header) if header is not None else 2
        while rec and rec[-1] == "" and len(rec) > width:
            rec = rec[:-1]
        first = rec[0].strip()
        if first == "Kernel Name":
            cur = {"kernel_name": rec[1].strip() if len(rec) > 1 else "",
                   "columns": [], "rows": []}
            kernels.append(cur)
            header = None
            continue
        if cur is None:
            if first.startswith("==") or first.startswith("WARNING"):
                continue
            raise NcuSourceError(
                "ncu_source_parse",
                f"line {lineno}: text before the first 'Kernel Name' line: "
                f"{','.join(rec)[:120]!r}")
        if header is None:
            if first != "Address":
                raise NcuSourceError(
                    "ncu_source_parse",
                    f"line {lineno}: expected the column header "
                    f"(\"Address\",\"Source\",…), got {first[:60]!r}")
            header = [c.strip() for c in rec]
            if len(header) < 2 or header[1] != "Source":
                raise NcuSourceError(
                    "ncu_source_parse",
                    f"line {lineno}: the header's second column is "
                    f"{header[1] if len(header) > 1 else None!r}, not 'Source'")
            cur["columns"] = header
            continue
        if not _HEX_RE.match(first):
            raise NcuSourceError(
                "ncu_source_parse",
                f"line {lineno}: {first[:40]!r} is not an instruction address")
        if len(rec) != len(header):
            raise NcuSourceError(
                "ncu_source_parse",
                f"line {lineno}: {len(rec)} cells under a {len(header)}-column "
                "header")
        cur["rows"].append({"address": int(first, 16), "text": rec[1],
                            "cells": dict(zip(header, rec))})
    if not kernels or not any(k["rows"] for k in kernels):
        raise NcuSourceError(
            "ncu_source_empty",
            "the report has no SASS source page: the profile did not collect "
            f"the {SOURCE_SECTION} section",
            hint="profile with mode full, detailed or sections (or add "
                 f"sections: [\"{SOURCE_SECTION}\"])")
    return kernels


def _row_of(r: dict, reasons: List[str]) -> dict:
    cells = r["cells"]
    def counters(columns):
        return {key: value for col, key in columns.items()
                if col in cells and (value := _num(cells[col], col))}
    out = counters(_COUNT_COLS)
    st, ni = {}, {}
    for col, raw in cells.items():
        rk = reason_key(col)
        if rk is None:
            continue
        v = _num(raw, col)
        if v:
            (ni if rk[1] else st)[rk[0]] = v
    if st:
        out["stall"] = st
    if ni:
        out["stall_ni"] = ni
    mem = counters(_MEM_COLS)
    for col, key in _MEM_TEXT_COLS.items():
        s = (cells.get(col) or "").strip()
        if s and s != "-":
            mem[key] = s
    if mem:
        out["mem"] = mem
    return out


# across launches the conflict degree takes the max, counts sum
_MAX_KEYS = frozenset({"smem_conflict_ways"})


def _merge_rows(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict):
            d = dict(out.get(k) or {})
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and isinstance(d.get(kk), (int, float)):
                    d[kk] = max(d[kk], vv) if kk in _MAX_KEYS else d[kk] + vv
                elif kk not in d:
                    d[kk] = vv
            out[k] = d
        elif isinstance(v, (int, float)):
            out[k] = (out.get(k) or 0) + v
    return out


def identity_json(instructions: Sequence[Sequence]) -> str:
    """Canonical ``[[addr, ic32], ...]`` text, as ``JSON.stringify`` writes it."""
    return json.dumps([[int(a), str(ic)] for a, ic in instructions],
                      separators=(",", ":"))


def sass_sha256(instructions: Sequence[Sequence]) -> str:
    return hashlib.sha256(identity_json(instructions).encode()).hexdigest()


def build_sidecar(kernels: List[dict], *, symbol: str,
                  disasm: Sequence[Tuple[int, int, str]], arch: Optional[str],
                  meta: Optional[dict] = None) -> dict:
    """Freeze ``symbol``'s page into the sidecar, proving the join against the
    profiled cubin's ``disasm`` rows, or refuse with the first differences."""
    blocks = [k for k in kernels if k["kernel_name"] == symbol]
    if not blocks:
        names = sorted({k["kernel_name"] for k in kernels})
        raise NcuSourceError(
            "ncu_source_kernel",
            f"the report's source page is for {names}, not {symbol!r}",
            detail={"kernels": names, "function": symbol})
    rows0 = blocks[0]["rows"]
    base = rows0[0]["address"]
    offs = [r["address"] - base for r in rows0]
    gaps = [i for i in range(1, len(offs)) if offs[i] - offs[i - 1] != INSN_BYTES]
    if gaps:
        i = gaps[0]
        raise NcuSourceError(
            "ncu_source_layout",
            f"the page's addresses are not one contiguous function: row {i} "
            f"sits at +{offs[i]:#x} after +{offs[i - 1]:#x}",
            detail={"row": i})
    dis = list(disasm)
    mism = []
    if len(dis) != len(rows0):
        mism.append({"why": "length", "ncu_rows": len(rows0),
                     "cubin_rows": len(dis)})
    for i, (off, r) in enumerate(zip(offs, rows0)):
        if i >= len(dis):
            break
        a, _ic, txt = dis[i]
        if a != off or opcode_of(r["text"]) != opcode_of(txt):
            mism.append({"addr": off, "ncu": " ".join(r["text"].split()),
                         "cubin_addr": a, "cubin": txt})
            if len(mism) >= 8:
                break
    if mism:
        raise NcuSourceError(
            "ncu_source_mismatch",
            "the report's SASS does not line up with the profiled cubin "
            f"({len(mism)} difference(s) shown): refusing rather than "
            "shifting stalls onto the wrong rows",
            hint="re-profile; if it repeats, the report is not of this cubin",
            detail={"differences": mism, "base_address": f"{base:#x}"})
    for extra in blocks[1:]:
        if [r["address"] - extra["rows"][0]["address"] for r in extra["rows"]] != offs \
                or [opcode_of(r["text"]) for r in extra["rows"]] \
                != [opcode_of(r["text"]) for r in rows0]:
            raise NcuSourceError(
                "ncu_source_layout",
                f"the report holds {len(blocks)} results for {symbol!r} "
                "whose SASS differs", detail={"results": len(blocks)})
    reasons: List[str] = []
    for col in blocks[0]["columns"]:
        rk = reason_key(col)
        if rk and not rk[1] and rk[0] not in reasons:
            reasons.append(rk[0])
    rows = []
    for i, r in enumerate(rows0):
        row = _row_of(r, reasons)
        for extra in blocks[1:]:
            row = _merge_rows(row, _row_of(extra["rows"][i], reasons))
        # an unpredicated row executes whenever it is predicated on: record it once
        if row.get("pred_on") == row.get("threads"):
            row.pop("pred_on", None)
        rows.append({"addr": offs[i], **row})
    # nvdisasm text: ncu's branch operands hold absolute runtime targets
    texts = {a: " ".join(str(t).split()) for a, _ic, t in dis}
    # a count whose column no result lists was not collected: None, never 0
    listed = {_COUNT_COLS[c] for b in blocks for c in b["columns"] if c in _COUNT_COLS}
    counted = [k for k in ("samples", "not_issued", "executed", "threads") if k in listed]
    totals = {k: 0 if k in listed else None for k in ("samples", "not_issued", "executed", "threads")}
    totals.update(stall={}, stall_ni={})
    for row in rows:
        for k in counted:
            totals[k] += row.get(k, 0) or 0
        for k in ("stall", "stall_ni"):
            for rk, v in (row.get(k) or {}).items():
                totals[k][rk] = totals[k].get(rk, 0) + v
    ident = [[a, f"{ic:032x}" if isinstance(ic, int) else str(ic)]
             for a, ic, _t in dis]
    doc = {"schema": SCHEMA, "parser": PARSER_VERSION, "function": symbol,
           "arch": arch, "results": len(blocks),
           "reasons": reasons, "totals": totals, "rows": rows,
           "top": top_rows({"rows": rows, "totals": totals}, texts=texts),
           "sass_identity": {"arch": arch, "instructions": ident},
           "sass_sha256": sass_sha256(ident),
           "ncu": {"base_address": f"{base:#x}",
                   "columns": list(blocks[0]["columns"])}}
    if meta:
        for k, v in meta.items():
            if k == "ncu":
                doc["ncu"].update(v or {})
            elif k not in doc:
                doc[k] = v
    return doc


def top_rows(doc: dict, n: int = TOP_ROWS,
             texts: Optional[Dict[int, str]] = None) -> List[dict]:
    """The ``n`` most-sampled rows; ``reason`` is the largest, ties alphabetical."""
    if texts is None and isinstance(doc.get("top"), list):
        # a page stored before the rule for a row with threads and no count kept a zero: read it again from its row
        rows = {r.get("addr"): r for r in doc.get("rows") or []}
        return [dict(t, executed=_executed(doc, rows[t.get("addr")])) if t.get("addr") in rows else t
                for t in doc["top"][:n]]
    total = (doc.get("totals") or {}).get("samples") or 0
    hot = sorted((r for r in doc.get("rows") or [] if r.get("samples")),
                 key=lambda r: (-r["samples"], r["addr"]))[:n]
    out = []
    for r in hot:
        st = r.get("stall") or {}
        top = min(st.items(), key=lambda kv: (-kv[1], kv[0]))[0] if st else None
        out.append({"addr": r["addr"], "text": (texts or {}).get(r["addr"], ""),
                    "samples": r["samples"],
                    "share": (r["samples"] / total) if total else None,
                    "reason": top, "executed": _executed(doc, r)})
    return out


def _executed(doc: dict, row: dict) -> Optional[int]:
    """A row's executed count, as the page reads it (ncusource.js timesRun): None where the page counted no
    instructions (its total is None), or where the row has threads but no count, since the page leaves out a zero and
    a value ncu did not give alike; else the count, 0 for none."""
    if "executed" in (doc.get("totals") or {}) and doc["totals"]["executed"] is None:
        return None
    return row.get("executed") or (None if row.get("threads") else 0)


def sampled(doc: dict) -> Optional[bool]:
    """Whether the page's profile sampled warp stalls: a page of named metrics (mode 'metrics') has counts but no
    samples, which is not a kernel too brief to sample. None for a page that does not list its columns."""
    cols = (doc.get("ncu") or {}).get("columns")
    if not isinstance(cols, list):
        return None
    return any(str(c).startswith("Warp Stall Sampling") or reason_key(str(c)) for c in cols)


def summary_of(doc: dict) -> dict:
    """The page's counts at a glance; a count the profile did not collect is None (a page parsed before that rule
    says 0)."""
    t = doc.get("totals") or {}
    return {"rows": len(doc.get("rows") or []), "samples": t.get("samples", 0),
            "not_issued": t.get("not_issued", 0),
            "executed": t.get("executed", 0), "results": doc.get("results", 1),
            "sass_sha256": doc.get("sass_sha256"), "sampled": sampled(doc),
            "top": top_rows(doc)}


def _top_reason(row: dict) -> Optional[str]:
    st = row.get("stall") or {}
    return min(st.items(), key=lambda kv: (-kv[1], kv[0]))[0] if st else None


def page_reasons(doc: dict) -> List[str]:
    """Stall reasons a page names: its columns', then any a row carries."""
    out = list(doc.get("reasons") or [])
    for k in ((doc.get("totals") or {}).get("stall") or {}):
        if k not in out:
            out.append(k)
    return out


def view_rows(doc: dict, *, top: int = 0, min_share: float = 0.0,
              reason: Optional[str] = None,
              texts: Optional[Dict[int, str]] = None) -> dict:
    """Sampled rows hottest first, filtered by ``min_share``, ``reason`` and
    ``top`` (0: all); ties go to the lower address. ``idx`` is 0-based."""
    rows = doc.get("rows") or []
    total = (doc.get("totals") or {}).get("samples") or 0
    sampled = [(i, r) for i, r in enumerate(rows) if r.get("samples")]

    def share(r):
        return r["samples"] / total if total else 0.0

    matched = [(i, r) for i, r in sampled
               if share(r) >= (min_share or 0.0)
               and (reason is None or (r.get("stall") or {}).get(reason))]

    def key(ir):
        r = ir[1]
        n = (r.get("stall") or {}).get(reason, 0) if reason else r["samples"]
        return (-n, r.get("addr", 0))

    matched.sort(key=key)
    shown = matched[:top] if top else matched
    out = []
    for i, r in shown:
        row = {"idx": i, "addr": f"0x{int(r.get('addr', 0)):04x}",
               "samples": r["samples"],
               # four significant digits keep rare nonzero shares
               "share": float(f"{share(r):.4g}") if total else None}
        if reason:
            row["reason_samples"] = (r.get("stall") or {}).get(reason, 0)
        row["reason"] = _top_reason(r)
        row["executed"] = _executed(doc, r)
        for k, v in r.items():
            if k not in row and k != "addr":
                row[k] = v
        if texts is not None:
            row["text"] = texts.get(r.get("addr"), "")
        out.append(row)
    return {"rows_total": len(rows), "rows_sampled": len(sampled),
            "rows_matched": len(matched), "rows_shown": len(out),
            "rows_cut": len(matched) - len(out), "rows": out}


def view_text(view: dict, *, samples: int, reason: Optional[str] = None,
              with_text: bool = True) -> str:
    """``view_rows`` as a legend line, then one TSV line a row."""
    cols = ["idx", "addr", "samples", "share"] + ([reason] if reason else []) \
        + ["reason", "executed"] + (["text"] if with_text else [])
    legend = (f"# {view['rows_shown']} of {view['rows_matched']} rows"
              + (f" with {reason} samples" if reason else "")
              + f" ({view['rows_sampled']} of {view['rows_total']} sampled), "
              + (f"by {reason} samples" if reason else "hottest first")
              + ". Tab-separated: " + " ".join(cols)
              + f" (idx from 0, the UI's # is idx+1; share of all {samples} "
              "samples; reason: the row's top stall reason)")
    lines = [legend]
    for r in view["rows"]:
        cells = [str(r["idx"]), r["addr"], str(r["samples"]),
                 "-" if r["share"] is None else f"{r['share'] * 100:.3g}%"]
        if reason:
            cells.append(str(r.get("reason_samples", 0)))
        cells += [r.get("reason") or "-", "-" if r.get("executed", 0) is None else str(r.get("executed", 0))]
        if with_text:
            cells.append(" ".join(str(r.get("text") or "").split()))
        lines.append("\t".join(cells))
    return "\n".join(lines)


def disasm_rows(cubin: "bytes | str", symbol: str) -> List[Tuple[int, int, str]]:
    from ..inline_sass import matcher
    fns, _data = matcher.decode_functions(cubin)
    rows = fns.get(symbol)
    if rows is None:
        raise NcuSourceError(
            "ncu_source_kernel",
            f"the profiled cubin has no function {symbol!r} "
            f"(present: {sorted(fns)})", detail={"present": sorted(fns)})
    if any(ic is None for ic in rows.ics):
        raise NcuSourceError(
            "ncu_source_encodings",
            "nvdisasm returned rows without encodings, so the listing "
            "identity cannot be stated")
    return list(zip(rows.addrs, rows.ics, rows.texts))


def extract(report_path: str, *, cubin: "bytes | str", symbol: str,
            arch: Optional[str], meta: Optional[dict] = None,
            ncu: Optional[str] = None) -> dict:
    """Report and the cubin it profiled -> the sidecar, or NcuSourceError."""
    ncu = ncu or resolve_ncu()
    text = export_source_csv(report_path, ncu=ncu)
    kernels = parse_source_csv(text)
    dis = disasm_rows(cubin, symbol)
    m = dict(meta or {})
    m.setdefault("ncu", {})
    m["ncu"] = dict(m["ncu"], host_version=ncu_version(ncu))
    return build_sidecar(kernels, symbol=symbol, disasm=dis, arch=arch, meta=m)


def collects_source(mode: str, sections: Sequence[str], metrics: Optional[Sequence[str]] = None) -> bool:
    """Whether a profile collects the source page: ``full``/``detailed`` always, others when the section is named,
    and mode ``metrics`` when it names one of the section's per-instruction metrics (SOURCE_METRICS)."""
    return mode in ("full", "detailed") or SOURCE_SECTION in (sections or ()) \
        or (mode == "metrics" and any(m in SOURCE_METRICS for m in metrics or ()))

"""Build a candidate and read its entry's signature. A ``.cu`` compiles with ``nvcc -cubin``,
the task's flags and ``-Xptxas -v``; a ``__sass__`` source builds through ``lineinfo-split
inline-sass``; a ``.cubin`` is taken as is. The verdict store judges each schedule
(:attr:`Built.unverified_schedule`), failing closed when no verified record or readable report
vouches for the bytes, and the contract audit marks below_contract regardless. A ``//
climb-launch: block = 256; grid = cdiv(n, 1024)`` line carries a launch. The signature gate
compares the cubin's parameter block (``EIATTR_KPARAM_INFO``) and the source's kinds."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import time
from dataclasses import dataclass, field

from rsi_core import sched_presets as _presets
from rsi_core.elf_sections import sections as elf_sections
from rsi_core.io import atomic_path
from rsi_core.mathmode import math_mode, with_default_math

#: how a climb build turns fast math off (the task's nvcc_flags, or try's --nvcc-flag)
MATH_OPT_OUT = "--no-fast-math in [build] nvcc_flags or try --nvcc-flag"

EIATTR_PARAM_CBANK = 0x0A
EIATTR_KPARAM_INFO = 0x17
EIATTR_KPARAM_INFO_V2 = 0x45           # cudaparsers/src/nvinfo.rs; not decoded here
# Writable device globals: zero-initialized and initialized __device__ data.
GLOBAL_SECTIONS = (".nv.global", ".nv.global.init")
_SASS_RE = re.compile(r"(?<![A-Za-z0-9_])__sass__\s*\(")


def inline_sass_source(src: str) -> bool:
    """Is ``src`` built by the inline-SASS CLI rather than nvcc? kernelbox.iterate's test, which reads a block
    only in code, or a __sass__( anywhere, as climb always has, since its fake toolchain marks a build in a
    comment. A comment that names __clk__ leaves plain CUDA to nvcc."""
    from .._inline_sass_prestep import _has_inline_sass
    return bool(_SASS_RE.search(src)) or _has_inline_sass(src)
_LAUNCH_RE = re.compile(r"^\s*//\s*climb-launch:\s*(.+?)\s*$", re.M)
# Unverified-schedule rows the journal keeps; the full report stays with the candidate.
MAX_DEPS = 16
# The presets an inline-SASS report may name: those the products run (kerneltools.sassedit.sched
# ENGINE_MODES), by their new names; any other is an unknown state. A report from before release K
# names a preset by its old name, read as its new one.


def offered_modes() -> tuple:
    from kerneltools import sassedit as _se_api
    return _se_api.ENGINE_MODES


# the preset a safe twin is built in (lineinfo-split inline-sass --safe-twin): no lowering, verified
SAFE_TWIN_MODE = "nvidia_mimicry"
# The floor-audit fields that are findings (sched_explain.audit_unverified).
AUDIT_FINDINGS = ("deps", "changes", "error", "unmapped", "records")


class _NotBuilt(Exception):
    """nvcc failed, so the temp it wrote into is not published."""


class BuildError(RuntimeError):
    pass


@dataclass
class Built:
    kind: str                     # "cu" | "sass" | "cubin"
    cubin: bytes
    source: str | None            # the source text, when there is one
    log: str = ""
    seconds: float = 0.0
    resources: dict = field(default_factory=dict)
    launch: dict = field(default_factory=dict)
    # None: ptxas's schedule, or one a report vouched for; else :func:`journal_marker`'s marker.
    unverified_schedule: dict | None = None
    sched_mode: str | None = None
    # The verdict store's word on these bytes: ``state``, ``line``, ``header``.
    verdict: dict | None = None
    # A source build's effective flags (a __sass__ build: its math switches); None: a cubin
    nvcc_flags: list | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.cubin).hexdigest()

    @property
    def math(self) -> dict | None:
        """The build's math record (rsi_core.mathmode), None when nvcc did not build it."""
        return None if self.nvcc_flags is None else math_mode(self.nvcc_flags,
                                                              opt_out=MATH_OPT_OUT)


def param_layout(cubin: bytes, entry: str) -> list | None:
    """``[(ordinal, offset, size)]`` of ``entry``'s parameters, then ``(-1, 0, bytes)`` for the
    block; None without ``.nv.info.<entry>`` (the last of that name), when the section table does
    not read, or with ``KPARAM_INFO_V2`` records (not decoded)."""
    try:
        info = {s.name: s for s in elf_sections(cubin, named=True)}.get(f".nv.info.{entry}")
    except ValueError:
        return None
    if info is None:
        return None
    data, i, params, block = cubin[info.offset:info.offset + info.size], 0, [], None
    while i + 4 <= len(data):
        fmt, attr = data[i], data[i + 1]
        if fmt == 4:
            n = struct.unpack_from("<H", data, i + 2)[0]
            val = data[i + 4:i + 4 + n]
            if attr == EIATTR_KPARAM_INFO and len(val) >= 12:
                _idx, ordinal, offset, flags = struct.unpack_from("<IHHI", val)
                params.append((int(ordinal), int(offset), int((flags >> 18) & 0x3FFF)))
            elif attr == EIATTR_KPARAM_INFO_V2:
                return None
            elif attr == EIATTR_PARAM_CBANK and len(val) >= 8:
                block = struct.unpack_from("<IHH", val)[2]
            i += 4 + n
        else:
            i += 4
    out = sorted(params)
    if block is not None:
        out.append((-1, 0, int(block)))
    return out


# The loader fills one table, constant bank 4 (and its mercury mirror), with the address of every
# .nv.global object, a header's constants included (libcu++'s cuda::std::__cpo::iter_swap from
# <cooperative_groups.h>, an empty byte nothing reads), so an entry there is state only when an
# instruction reads its slot. Any other relocation (the code's, or a __constant__ or __device__
# pointer initialised to a global's address) makes what it names state outright. The known limit:
# pointer arithmetic from one global into another reaches an object no relocation names.
_ADDRESS_TABLE = (".nv.constant4", ".nv.merc.nv.constant.pic")
_SLOT_READ = re.compile(r"\bc\[0x4\]\[([^\]]*)\]")
STT_SECTION = 3


def device_globals(cubin: bytes) -> list:
    """Writable device globals the kernel can reach (symbols, else section names): state
    outliving a launch (see _ADDRESS_TABLE)."""
    try:
        hdrs = elf_sections(cubin, named=True)
    except ValueError:
        return []
    glob = {i for i, h in enumerate(hdrs) if h.name in GLOBAL_SECTIONS and h.size > 0}
    if not glob:
        return []
    objs = {i: set() for i in glob}        # a global section -> its objects' names
    try:
        syms, hits, slots = {}, set(), {}  # hits: the names of the objects the kernel reaches
        for t, h in enumerate(hdrs):
            if h.type == 2:                                         # SHT_SYMTAB
                syms[t] = _symbols(cubin, hdrs, t)
                for nm, typ, s in syms[t]:
                    if s in glob and typ != STT_SECTION and nm:
                        objs[s].add(nm)
        for h in hdrs:
            if not (h.name or "").startswith((".rel", ".nv.merc.rel")):
                continue
            tgt = hdrs[h.info].name or ""
            if tgt.startswith((".debug", ".nv_debug", ".nv.merc.debug")):
                continue                                # a line or frame table reaches no data
            if h.link not in syms:
                syms[h.link] = _symbols(cubin, hdrs, h.link)
            size = 24 if "rela" in h.name else 16
            for k in range(h.size // size):
                off, info = struct.unpack_from("<QQ", cubin, h.offset + size * k)
                nm, typ, s = syms[h.link][info >> 32]
                if s not in glob:
                    continue
                # a section's own symbol may point at any object in it
                named = (objs[s] or {hdrs[s].name}) if typ == STT_SECTION else {nm}
                if tgt in _ADDRESS_TABLE:
                    slots.setdefault(off, set()).update(named)
                else:
                    hits.update(named)
        hits |= _slots_read(cubin, slots)
    except (struct.error, IndexError, ValueError):
        # unreadable: every global counts
        hits = {nm for s in glob for nm in (objs[s] or {hdrs[s].name})}
    return sorted(hits)


def _symbols(cubin: bytes, hdrs: list, t: int) -> list:
    """Symbol table ``t``'s entries as ``(name, type, section index)``."""
    h, out = hdrs[t], []
    stroff = hdrs[h.link].offset
    for k in range(h.size // 24):
        st_name, info, _other, shndx = struct.unpack_from("<IBBH", cubin, h.offset + 24 * k)
        end = cubin.index(b"\0", stroff + st_name)
        out.append((cubin[stroff + st_name:end].decode("ascii", "replace"), info & 0xF, shndx))
    return out


def _slots_read(cubin: bytes, slots: dict) -> set:
    """What the 8-byte address-table ``slots`` (offset -> names) an instruction reads hold: each
    slot the read's bytes cover, 16 or 32 for a .128 or .256 opcode and 8 otherwise. Everything when the code
    cannot be read, or a register picks the bank or the slot."""
    if not slots:
        return set()
    from rsi_core import nvdisasm
    try:
        text = nvdisasm.disasm(cubin)
    except (nvdisasm.Error, nvdisasm.Unavailable):
        text = "cx["
    out = set()
    for line in text.splitlines():
        if "cx[" in line:
            return {nm for names in slots.values() for nm in names}
        for at in _SLOT_READ.findall(line):
            if at in ("RZ", "URZ"):
                a = 0                                   # c[0x4][RZ] is slot 0
            elif re.fullmatch(r"0x[0-9a-f]+", at):
                a = int(at, 16)
            else:
                return {nm for names in slots.values() for nm in names}
            op = re.search(r"\*/\s*(?:@!?U?P\w+\s+)?(\S+)", line)
            bits = [int(x) for x in (op.group(1).split(".") if op else ()) if x in ("128", "256")]
            width = max(bits, default=64) // 8
            for off, names in slots.items():
                if off < a + width and a < off + 8:
                    out |= names
    return out


def source_signature(src: str, entry: str) -> list | None:
    """``entry``'s parameter kinds, ``("ptr", type)`` or ``("scalar", type)``; None when the
    declaration cannot be found (a macro, a template)."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", src, flags=re.S)
    for m in re.finditer(r"\b%s\s*\(" % re.escape(entry), text):
        head = text[max(0, m.start() - 300):m.start()]
        if "__global__" not in head.split(";")[-1].split("}")[-1]:
            continue
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        body = text[m.end():j - 1]
        parts, depth, cur = [], 0, ""
        for ch in body:
            if ch in "(<[":
                depth += 1
            elif ch in ")>]":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        if cur.strip():
            parts.append(cur)
        sig = []
        for p in parts:
            p = re.sub(r"\b(const|volatile|__restrict__|__restrict|restrict)\b", " ", p)
            p = re.sub(r"=.*$", "", p)
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_:]*|\*|&", p)
            if len(toks) >= 2 and re.match(r"[A-Za-z_]", toks[-1]) and toks[-2] not in ("::",):
                toks = toks[:-1]            # the parameter's name
            kind = "ptr" if "*" in toks else "scalar"
            sig.append((kind, " ".join(t for t in toks if t != "*")))
        if sig == [("scalar", "void")]:
            sig = []
        return sig
    return None


def signature_problem(base: dict, cand: dict) -> str | None:
    """Why ``cand`` cannot launch with the task's args, judged against the baseline, or None."""
    def norm(v):                      # JSON gives lists where the reader gives tuples
        return None if v is None else [tuple(x) for x in v]
    bl, cl = norm(base.get("layout")), norm(cand.get("layout"))
    if cl is None and cand.get("source_sig") is None:
        return ("the cubin's parameter layout cannot be read (no KPARAM_INFO records, or "
                "only KPARAM_INFO_V2) and there is no source to read it from: pass the .cu")
    if bl is not None and cl is not None and bl != cl:
        def fmt(layout):
            return ", ".join(f"#{o}@{off}:{sz}B" for o, off, sz in layout)
        return (f"the entry's parameter block changed: baseline {len(bl)} params "
                f"[{fmt(bl)}], candidate {len(cl)} [{fmt(cl)}]")
    bs, cs = norm(base.get("source_sig")), norm(cand.get("source_sig"))
    if bs is not None and cs is not None:
        if len(bs) != len(cs):
            return f"the entry takes {len(cs)} parameters; the task passes {len(bs)}"
        for i, (b, c) in enumerate(zip(bs, cs)):
            if b[0] != c[0]:
                return (f"parameter {i} is a {c[0]} ({c[1]}); the task passes a "
                        f"{b[0]} ({b[1]})")
            if b[0] == "scalar" and b[1] != c[1]:
                return f"parameter {i} is {c[1]!r}; the task passes {b[1]!r}"
    return None


def launch_from_source(src: str) -> dict:
    """A source's ``// climb-launch:`` override as ``{key: expr}``."""
    out = {}
    for m in _LAUNCH_RE.finditer(src):
        for part in re.split(r";", m.group(1)):
            if not part.strip():
                continue
            k, eq, v = part.partition("=")
            k = k.strip()
            if not eq or k not in ("grid", "block", "smem"):
                raise BuildError(f"climb-launch: {part.strip()!r} is not "
                                 "grid|block|smem = <expression>")
            v = v.strip()
            out[k] = int(v) if re.fullmatch(r"\d+", v) else v
    return out


def _end(e) -> dict:
    return {k: e[k] for k in ("line", "sass_row", "sass") if isinstance(e, dict) and k in e}


def _dicts(v, bad: list, name: str) -> list:
    """A list field's dict entries; another type is noted in ``bad`` (the marker stands)."""
    if v is None:
        return []
    if not isinstance(v, list):
        bad.append(f"{name} is a {type(v).__name__}, not a list")
        return []
    return [x for x in v if isinstance(x, dict)]


def journal_marker(u) -> dict:
    """The journal's copy of an inline-SASS ``unverified_schedule``: kinds, reason, modes,
    bypassed checks and the first :data:`MAX_DEPS` rows."""
    if not isinstance(u, dict):
        return {"kind": "unreadable", "kinds": ["unreadable"], "deps": [],
                "reason": f"the report's unverified_schedule is not an object: {u!r:.200}"}
    kind = str(u.get("kind") or "unknown")
    kinds = [kind]
    also = u.get("also")
    if isinstance(also, dict) and also.get("kind") and str(also["kind"]) not in kinds:
        kinds.append(str(also["kind"]))
    if ("pairs" in u or "law_digest" in u) and "below_contract" not in kinds:
        # The below-contract label joined another marker (raw words, force).
        kinds.append("below_contract")
    out = {"kind": kind, "kinds": kinds, "reason": str(u.get("reason") or "")}
    for k in ("refused_mode", "shipped_mode", "note", "preview",
              # below_contract's evidence.
              "guaranteed", "pairs", "sites", "law_digest"):
        if u.get(k) is not None:
            out[k] = canonical_mode(u[k]) if k.endswith("_mode") else u[k]
    if isinstance(also, dict) and also.get("reason"):
        out["also_reason"] = str(also["reason"])
    bad: list = []
    forced = _dicts(u.get("forced"), bad, "forced")
    if forced:
        out["forced"] = [{k: f[k] for k in ("code", "message", "line", "block") if k in f}
                         for f in forced]
    deps = _dicts(u.get("deps"), bad, "deps")
    out["deps"] = []
    for d in deps[:MAX_DEPS]:
        row = {k: d[k] for k in ("sentence", "fix", "rule", "reg", "need", "pinned", "short")
               if d.get(k) is not None}
        for end in ("producer", "consumer"):
            if _end(d.get(end)):
                row[end] = _end(d[end])
        out["deps"].append(row)
    if len(deps) > MAX_DEPS:
        out["deps_total"] = len(deps)
    changes = _dicts(u.get("changes"), bad, "changes")
    if changes:
        # {row, stall: [old, new], ...}: rows the floor check changes.
        out["changes"] = changes[:MAX_DEPS]
        if len(changes) > MAX_DEPS:
            out["changes_total"] = len(changes)
    if bad:
        out["malformed"] = bad
    return out


def canonical_mode(mode):
    """A report's mode by its new name (exact_safe reads as nvidia_mimicry); anything else as it is,
    so an unknown name stays visible to the check that refuses it."""
    try:
        return _presets.canonical(mode) if isinstance(mode, str) else mode
    except ValueError:
        return mode


def no_report_marker(why: str) -> dict:
    """The marker of a ``__sass__`` build whose report cannot be read: nothing vouches for it."""
    return {"kind": "no_report", "kinds": ["no_report"], "deps": [],
            "reason": "the inline-SASS report cannot vouch for this cubin: " + why}


def cubin_marker() -> dict:
    """The marker of a bare ``.cubin`` the verdict store does not know."""
    return {"kind": "cubin", "kinds": ["cubin"], "deps": [],
            "reason": "the verdict store holds no verified record of this .cubin, so "
                      "climb cannot tell ptxas's schedule from a hand-edited one (kbox "
                      "sass prints its hazard findings, --allow-hazard included); try "
                      "the source instead (.cu, __sass__ blocks included)"}


def judge(b: "Built", arch: str, marker: dict | None) -> dict | None:
    """``marker`` joined with the store's kinds and the contract audit's below_contract sites."""
    from kerneltools import sassedit as _se_api
    from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
    audit = None
    try:
        audit = _se_api.contract_audit(b.cubin, arch) if arch else None
        v = _se_api.cubin_verdict(b.cubin)
    except (OSError, ValueError, Unusable) as e:
        # a store that fails reads unverified, and so does a libidwalk that cannot walk the
        # verifier's trees, its text naming the fix; an audit that finished still decides below
        v = {"state": "unverified", "kinds": [], "sha256": b.sha256, "sites": None,
             "law_digest": None, "from": [], "line": "unverified (verdict store: %s)" % e,
             "why": "verdict store: %s" % e}
    if audit is not None and audit.get("state") == "unsafe" and v["state"] != "below_contract":
        # The audit's own result decides.
        v = dict(v, state="below_contract", guaranteed=False,
                 kinds=list(dict.fromkeys(list(v.get("kinds") or []) + ["below_contract"])),
                 sites=v.get("sites") or audit.get("sites"), line=None, header=None)
    b.verdict = {"state": v["state"], "line": v.get("line") or _se_api.verdict_line(v),
                 "header": v.get("header") or _se_api.verdict_header(v)}
    if audit is not None and audit.get("state") != "clean":
        b.verdict["contract_audit"] = {k: audit.get(k) for k in ("state", "sites", "reason")}
    if v["state"] == "verified" and marker is None:
        return None
    if marker is None:
        marker = {"kind": (v["kinds"] or ["unverified"])[0], "kinds": [], "deps": [],
                  "reason": "the verdict store holds no verified record of these bytes "
                            "(%s)" % b.verdict["line"]}
    marker["kinds"] = list(dict.fromkeys(list(marker.get("kinds") or [marker["kind"]])
                                         + list(v["kinds"])))
    if "below_contract" in v["kinds"]:
        marker["guaranteed"] = False
        for k in ("sites", "law_digest"):
            if v.get(k) and marker.get(k) is None:
                marker[k] = v[k]
    # The detail the store keeps beside the kinds, as the report gave it.
    w = v.get("written") or {}
    for key, field_name in (("below_contract", "pairs"), ("forced", "forced")):
        got = list(w.get(key) or []) + [x for c in w.get("carried") or ()
                                        for x in c.get(key) or []]
        if got and not marker.get(field_name):
            marker[field_name] = ([p for x in got for p in x.get("pairs") or []]
                                  if field_name == "pairs" else got)
    if audit is not None and audit.get("state") == "unsafe" and not marker.get("contract"):
        # the audit's own pairs, so a refusal of ptxas's output says where
        # (an agent bisected its source over seven tries to find "1 sites")
        rows = contract_rows(audit)
        # bounded like deps: an unrolled loop can repeat one pair hundreds of times
        marker["contract"] = rows[:MAX_DEPS]
        if len(rows) > MAX_DEPS:
            marker["contract_total"] = len(rows)
    marker["verdict"] = b.verdict["line"]
    return marker


def contract_rows(audit: dict) -> list:
    """Each read the contract audit found below NVIDIA's contract, as a sentence naming its rows."""
    # the pcs lead and the kernel trails: a long mangled symbol first hid both behind the CLI's trim
    return [f"{s['reg']} written at 0x{16 * s['writer']:04x} is read at "
            f"0x{16 * s['reader']:04x}, spaced {s['spacing']} cycles where NVIDIA's contract "
            f"needs {s['contract']}, in {k}"
            for k, sites in sorted((audit.get("kernels") or {}).items()) for s in sites or ()
            if isinstance(s, dict) and all(isinstance(s.get(x), int)
                                           for x in ("writer", "reader", "spacing", "contract"))]


def read_sass_report(path: str, cubin: bytes) -> tuple:
    """``(marker, mode)`` from the inline-SASS report: None for a PASS of exactly ``cubin``,
    else its marker, or :func:`no_report_marker` when unreadable or foreign."""
    name = os.path.basename(path)
    try:
        # a jailed tool can plant the report as a link to climb.json, which holds the hidden-input secret
        with open(path, encoding="utf-8", opener=nofollow) as f:
            rep = json.load(f)
    except FileNotFoundError:
        return no_report_marker(f"{name} was not written"), None
    except OSError as e:
        if e.errno == errno.ELOOP:
            return no_report_marker(f"{name} is a symlink, which climb never follows"), None
        return no_report_marker(f"{name} is not JSON ({e})"), None
    except ValueError as e:
        return no_report_marker(f"{name} is not JSON ({e})"), None
    if not isinstance(rep, dict):
        return no_report_marker(f"{name} is not a JSON object"), None
    sched = rep.get("sched")
    mode = canonical_mode(sched.get("mode")) if isinstance(sched, dict) else None
    if rep.get("ok") is not True or rep.get("code") != "PASS":
        return no_report_marker(f"{name} is not a PASS (code {rep.get('code')!r})"), mode
    if rep.get("sha_b") != hashlib.sha256(cubin).hexdigest():
        return no_report_marker(f"{name} describes other bytes (its sha_b "
                                f"{str(rep.get('sha_b'))[:12]} is not the cubin's)"), mode
    if "unverified_schedule" not in rep:
        return no_report_marker(f"{name} has no unverified_schedule field (a lineinfo-split "
                                "from before 2026-09-29)"), mode
    u = rep["unverified_schedule"]
    if u is not None:
        return journal_marker(u), mode
    if mode not in offered_modes():
        return no_report_marker(f"{name} names no known scheduling mode (sched.mode "
                                f"{mode!r})"), mode
    audit = sched.get("audit")
    if audit is not None and (not isinstance(audit, dict)
                              or any(audit.get(k) for k in AUDIT_FINDINGS)):
        return no_report_marker(f"{name}'s floor audit lists findings, yet it names no "
                                "unverified schedule"), mode
    return None, mode


def marker_summary(u: dict, *, head: bool = False) -> str:
    """One line: kinds, reason (not with ``head``), modes and row count."""
    s = f"UNVERIFIED schedule ({', '.join(u.get('kinds') or [u.get('kind', '?')])})"
    if u.get("reason") and not head:
        s += f": {u['reason']}"
    modes = [f"{k.split('_')[0]} {u[k]}" for k in ("refused_mode", "shipped_mode") if u.get(k)]
    if modes:
        s += f" ({', '.join(modes)})"
    n = u.get("deps_total") or len(u.get("deps") or [])
    if n:
        s += f"; {n} row{'s' if n != 1 else ''} below the floor"
    n = u.get("contract_total") or len(u.get("contract") or [])
    if n:
        s += f"; {n} read{'s' if n != 1 else ''} below NVIDIA's contract"
    return s


def marker_rows(u: dict, limit: int | None = None) -> list:
    """The marker's rows as lines: each read below NVIDIA's contract, each dependency's sentence
    and fix, bypassed checks, the changed-row count and the note."""
    # the contract sites first: a default limit of 3 rows must not hide them behind deps
    out = [str(c) for c in u.get("contract") or []]
    if u.get("contract_total"):
        out.append(f"(the first {len(u.get('contract') or [])} of {u['contract_total']} reads "
                   "below NVIDIA's contract)")
    for d in u.get("deps") or []:
        line = str(d.get("sentence") or (f"{d.get('rule')} on {d.get('reg')}: needs "
                                         f"{d.get('need')} cycles, pinned {d.get('pinned')}"))
        out.append(line + (f" Fix: {d['fix']}" if d.get("fix") else ""))
    for f in u.get("forced") or []:
        where = f" (line {f['line']})" if f.get("line") else ""
        out.append(f"forced {f.get('code')}{where}: {f.get('message', '')}")
    for c in u.get("changes") or []:
        what = ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in c.items()
                         if isinstance(v, list) and len(v) == 2)
        out.append(f"row {c.get('row')} passes the floor check only as {what or 'changed'}")
    if u.get("note"):
        out.append(str(u["note"]))
    if u.get("malformed"):
        out.append("malformed report fields: " + "; ".join(u["malformed"]))
    more = [f"{u[k]} {k[:-6]}" for k in ("deps_total", "changes_total") if u.get(k)]
    if more and u.get("report"):
        out.append(f"the journal keeps {MAX_DEPS} of {' and '.join(more)}; all in {u['report']}")
    if limit is not None and len(out) > limit:
        out = out[:limit] + [f"(+{len(out) - limit} more)"]
    return out


_PTXAS_RE = re.compile(r"Used (\d+) registers")
_SPILL_RE = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_SMEM_RE = re.compile(r"(\d+) bytes smem")


def _ambient_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    from kerneltools.cuda_toolchain import system_cuda_roots
    return next((p for root in system_cuda_roots()
                 if os.path.isfile(p := os.path.join(root, "bin", "nvcc"))), None)


class Toolchain:
    def nvcc(self) -> str:
        from rsi_core import toolkit
        try:
            found = toolkit.resolve("nvcc", _ambient_nvcc)      # under an epoch the root's alone
        except ValueError as exc:
            raise BuildError(str(exc)) from None
        if found:
            return found
        raise BuildError("nvcc not found: put the pinned CUDA toolkit's bin on PATH or set "
                         "KBOX_CUDA_HOME")

    def compile_cu(self, src_path, out_path, arch, flags, entry) -> tuple:
        # nvcc writes into a private dir, so the bytes recorded as ptxas's are the ones it wrote.
        import tempfile
        priv = tempfile.mkdtemp(prefix=".nvcc_out_",
                                dir=os.path.dirname(os.path.abspath(out_path)))
        try:
            try:
                # a derived build, so not flushed; a failed nvcc publishes nothing
                with atomic_path(out_path, suffix=".cubin", tmp_dir=priv, fsync=False) as tmp:
                    # gcc, which nvcc runs to preprocess, prints under a diagnostic the line it points
                    # at, read from the file a line directive names, so a candidate's `#line "<file>"`
                    # and `#error` put a line of that file into this log, which a build error returns
                    # to whoever posted the candidate. nvcc's own front end quotes the line of the text
                    # it compiled, headers included, so --brief-diagnostics turns its quote off too.
                    # The flags come after the candidate's own flags.
                    cmd = [self.nvcc(), f"-arch={arch}", "-cubin", *flags,
                           "-Xcompiler", "-fno-diagnostics-show-caret", "--brief-diagnostics=true",
                           "-Xptxas", "-v", "-o", tmp, src_path]
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                    log = (p.stdout + p.stderr).strip()
                    if p.returncode != 0:
                        raise _NotBuilt
                    with open(tmp, "rb") as f:
                        written = f.read()
                    from kerneltools import sassedit as _se_api
                    _se_api.record_compiled(written, arch=arch)          # ptxas's own output
            except _NotBuilt:
                pass
            return p.returncode == 0, log, self._resources(log, entry)
        finally:
            shutil.rmtree(priv, ignore_errors=True)

    # compile_cu records the bytes nvcc wrote (build_candidate does not).
    compile_cu.records_compiled = True

    def dither_cubin(self, arch) -> bytes:
        """The phase dither's cubin for ``arch``."""
        from kernelbox import phase_dither as pd
        return pd.dither_cubin(arch)

    def null_twin_cubin(self, arch, cluster=None) -> bytes:
        """The dither's null twin for ``arch`` and ``cluster``."""
        from kernelbox import phase_dither as pd
        return pd.null_twin_cubin(arch, cluster)

    def inline_sass(self, src_path, out_path, arch, *, safe_twin=False, math_flags=None) -> tuple:
        """``lineinfo-split inline-sass``: the cubin at ``out_path``, its report at ``out_path +
        ".json"``. ``safe_twin`` builds the source's nvidia_mimicry twin, a validation's reference;
        ``math_flags`` are the math switches it compiles with (None: the CLI's default)."""
        from kernelbox._kscope_cli import InlineSassError, run_kscope_cli
        subargs = ["inline-sass", src_path, "--arch", arch, "-o", out_path,
                   "--json", out_path + ".json"] + (["--safe-twin"] if safe_twin else [])
        subargs += [f"--nvcc-flag={f}" for f in math_flags or ()]
        try:
            p = run_kscope_cli(subargs, timeout_s=900)
        except InlineSassError as e:
            raise BuildError(str(e)) from None
        log = (p.stdout + p.stderr).strip()
        if p.returncode < 0:
            # Killed by a signal (the kernel at a memory cap, or a kill from outside): what it printed is only how
            # far it got, usually its start-up progress, so the build's error and build.log say so first.
            try:
                how = signal.Signals(-p.returncode).name
            except ValueError:
                how = f"signal {-p.returncode}"
            killed = f"inline-sass was killed by {how} ({p.returncode})"
            log = f"{killed} after printing:\n{log}" if log else f"{killed} before printing anything"
        return p.returncode == 0, log, {}

    @staticmethod
    def _resources(log: str, entry: str) -> dict:
        # ptxas -v prints one block per function; take the entry's.
        block = log
        m = re.search(r"Compiling entry function '%s'.*?(?=Compiling entry|\Z)"
                      % re.escape(entry), log, re.S)
        if m:
            block = m.group(0)
        out = {}
        if (r := _PTXAS_RE.search(block)):
            out["regs"] = int(r.group(1))
        if (s := _SPILL_RE.search(block)):
            out["stack"], out["spill_st"], out["spill_ld"] = map(int, s.groups())
        if (s := _SMEM_RE.search(block)):
            out["smem"] = int(s.group(1))
        return out

    def kernel_names(self, cubin: bytes):
        from kernelbox.cubin_run import cubin_kernel_names
        return cubin_kernel_names(cubin)

    def param_layout(self, cubin: bytes, entry: str):
        return param_layout(cubin, entry)

    def device_globals(self, cubin: bytes) -> list:
        return device_globals(cubin)

    def regcount(self, cubin: bytes, entry: str):
        try:
            from kerneltools.sassedit import declared_regcount
            return declared_regcount(cubin, entry)
        except Exception:
            return None


def nofollow(path: str, flags: int) -> int:
    """``open``'s opener for a file in ``cands/``, where a jailed tool of an earlier build may have
    planted a symlink (KernelScope's sandboxed climb): a link fails with ELOOP, never followed."""
    return os.open(path, flags | os.O_NOFOLLOW, 0o666)


def build_candidate(path: str, out_dir: str, task, *, flags=(), toolchain=None) -> Built:
    """Build ``path`` into ``out_dir/kernel.cubin`` beside a copy of the source; raises
    :class:`BuildError` with the compiler's words."""
    tc = toolchain or Toolchain()
    if os.path.islink(out_dir):
        raise BuildError(f"{out_dir} is a symlink, which a build never follows")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.monotonic()
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise BuildError(f"cannot read {path}: {e}") from None
    cubin_path = os.path.join(out_dir, "kernel.cubin")
    if data[:4] == b"\x7fELF":
        with open(cubin_path, "wb", opener=nofollow) as f:
            f.write(data)
        from kerneltools import sassedit as _se_api
        from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
        b = Built("cubin", data, None, seconds=time.monotonic() - t0)
        try:
            known = _se_api.verdict_verified(data)
        except Unusable as e:       # libidwalk missing or stale: refused with its fix
            raise BuildError("the verdict store cannot read this .cubin: %s" % e) from None
        b.unverified_schedule = judge(b, task.arch, None if known else cubin_marker())
        regs = tc.regcount(data, task.entry)
        if regs:
            b.resources["regs"] = regs
        return b
    try:
        src = data.decode("utf-8")
    except UnicodeDecodeError:
        raise BuildError(f"{path} is neither a cubin (ELF) nor UTF-8 CUDA source") from None
    src_path = os.path.join(out_dir, "source.cu")
    try:
        with open(src_path, "w", encoding="utf-8", opener=nofollow) as f:
            f.write(src)
    except OSError as e:
        raise BuildError(f"cannot write the candidate's copy: {e}") from None
    launch = launch_from_source(src)
    report = cubin_path + ".json"
    for stale in (cubin_path, report):
        # A reused build dir: an old file must never pass for this build's output.
        try:
            os.unlink(stale)
        except FileNotFoundError:
            pass
    try:
        # a user build: fast math unless the flags opt out or name their own math
        nvcc_flags = with_default_math(list(task.build["nvcc_flags"]) + list(flags))
    except ValueError as e:
        raise BuildError(f"nvcc flags: {e}") from None
    if inline_sass_source(src):
        # the inline-SASS CLI gets the math switches, whatever its own default
        nvcc_flags = math_mode(nvcc_flags)["flags"]
        ok, log, res = tc.inline_sass(src_path, cubin_path, task.arch, math_flags=nvcc_flags)
        kind = "sass"
    else:
        ok, log, res = tc.compile_cu(src_path, cubin_path, task.arch, nvcc_flags,
                                     task.entry)
        kind = "cu"
    with open(os.path.join(out_dir, "build.log"), "w", opener=nofollow) as f:
        f.write(log)
    if not ok:
        if kind == "sass":
            # The CLI's verdict and explained dependencies first; the engine's words follow.
            head = log.split("\n  reason (the engine's words):")[0].strip()
            raise BuildError(head[:1500] or log[-1500:])
        tail = "\n".join(line for line in log.splitlines()
                         if "error" in line.lower())[-1500:] or log[-1500:]
        raise BuildError(tail)
    with open(cubin_path, "rb", opener=nofollow) as f:
        cubin = f.read()
    b = Built(kind, cubin, src, log=log, seconds=time.monotonic() - t0,
              resources=res, launch=launch, nvcc_flags=nvcc_flags)
    marker = None
    if kind == "sass":
        marker, b.sched_mode = read_sass_report(report, cubin)
        if marker is not None and os.path.isfile(report):
            marker["report"] = os.path.abspath(report)
    elif not getattr(getattr(type(tc), "compile_cu", None), "records_compiled", False):
        # A test-double toolchain records nothing: use the bytes as read back.
        from kerneltools import sassedit as _se_api
        _se_api.record_compiled(cubin, arch=task.arch)
    b.unverified_schedule = judge(b, task.arch, marker)
    if "regs" not in b.resources:
        regs = tc.regcount(cubin, task.entry)
        if regs:
            b.resources["regs"] = regs
    return b

"""Read-only measured-table views per opcode and arch: pipes, stalls, latencies and pair floors.
Operand reads, hazards and kernel cost are operands.py, hazards.py and cost.py; their public names
are re-exported here."""
from __future__ import annotations

import json as _json
import os
import warnings as _warnings
from typing import Optional
import math as _math
import re as _re

from rsi_core import identity as _identity
from kerneltools import data_files as _data_files
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import timing_source as ts


# One analysis call asks the same per-row questions many times (cross_arch_note asks safe_stall on
# three arches per row), so a call-scoped memo answers repeats; outside a call nothing is memoized.
import contextlib as _contextlib  # noqa: E402
import contextvars as _contextvars  # noqa: E402

_ROW_MEMO = _contextvars.ContextVar("kbox_sassedit_row_memo", default=None)


@_contextlib.contextmanager
def _row_memo():
    if _ROW_MEMO.get() is not None:
        yield
        return
    tok = _ROW_MEMO.set({})
    try:
        yield
    finally:
        _ROW_MEMO.reset(tok)


_MISS = object()


def _memoized(kind: str, key: tuple, fn):
    m = _ROW_MEMO.get()
    if m is None:
        return fn()
    k = (kind,) + key
    v = m.get(k, _MISS)
    if v is _MISS:
        v = m[k] = fn()
    return v


_PIPE_PEAK = {  # measured peak warp-inst/SM/cy per pipe class; stall = ceil(4/peak)
    # A fallback only: PEAK_BY_ARCH is authoritative for scoreboard pipes. fma_packed equals fma_heavy in
    # rate; they differ in which sub-pipes they occupy, so what co-issues beside them (E0524).
    "fma_dual": 4.0, "fma_heavy": 2.0, "fma_packed": 2.0, "fma_wide": 1.0,
    "alu_light": 4.0, "alu_heavy": 2.0,
    "xu": 0.5, "fp64": 0.0625, "lsu": 0.5, "uniform": 4.0, "tensor": 0.25, "adu": 0.5, "cbu": 0.5,
}
# fp64 is full-rate on sm_100a (DADD/DSETP ~1.97 inst/SM/cy), not consumer sm_120a's ~0.0625.
_PIPE_PEAK_ARCH = {"sm_100a": {"fp64": 2.0}}


def _pipe_peak(cls, arch="sm_120a"):
    ov = _PIPE_PEAK_ARCH.get(arch, {})
    return ov[cls] if cls in ov else _PIPE_PEAK.get(cls)
# Which pipe an opcode issues on comes only from sass-isa's pipes.json (PIPE_IDENTITY.md, read by
# pipe_class_of); the tables here are kbox's rate data within the fma and alu families.
_CATALOG_FAMILY = {"pipe_fma": "fma", "pipe_fmaheavy": "fma_heavy", "pipe_alu": "alu"}

# The FMA port is two sub-pipes, each taking a warp-instruction every 2 cycles per SMSP; fma_dual
# alternates them.
_FMA_DUAL = frozenset(("FFMA", "FADD", "FMUL", "FADD32I", "FMUL32I", "FFMA32I", "FHADD", "FHFMA"))
# fma_packed holds both sub-pipes, so nothing on the FMA port fills its gap cycle: E0524 (sm_100a)
# measured HFMA2:FFMA = HFMA2:FFMA2 = 961 cycles per 480-instruction stream against HFMA2:LOP3 = 483.
# HMUL2 and HFMA2.BF16 are inherited from HFMA2, not measured; any other pipe_fma op is fma_packed too.
_FMA_PACKED = frozenset(("HFMA2", "HADD2", "HMUL2", "FFMA2"))
# fma_heavy (catalog pipe_fmaheavy) holds the heavy sub-pipe alone: IMAD:FFMA = 482, IMAD:FFMA2 = 961.
# A .WIDE/.HI IMAD/IMUL (fma_wide) halves the rate again.

# alu_light is the full dual rate (~3.87 warp-inst/SM/cy, stall 1); every other alu op is alu_heavy
# (~1.97, stall 2). IADD3 and LEA measure 1.97 in every form; IADD/MOV/SEL/IMNMX have a 3.87 form,
# captured as the peak.
_ALU_LIGHT = frozenset(("IADD", "MOV", "MOV32I", "ISETP", "FSETP", "SEL", "FSEL", "FMNMX", "IMNMX",
                        "FSET", "VIADD", "VIMNMX", "CS2R", "VOTE"))


# sm_100a dispatches 64-bit conversions to xu, not fp64 (the B200 cross-arch probe, E0137). A measured
# exception to pipes.json, whose sm_100a label is inherited: once the catalog measures fp64 there, it
# wins.
_CONV_NOT_FP64_ARCHES = frozenset({"sm_100a"})

from rsi_core.arches import ALL_ARCHS as _FLEET, canonical_arch as _canonical_arch  # noqa: E402
from rsi_core.edit_suspension import cubin_sm as _elf_sm  # noqa: E402
from rsi_core.distribution import advanced_refusal  # noqa: E402

FLEET_ARCHES = frozenset(_FLEET)


def cubin_sm(data: bytes) -> Optional[str]:
    """The fleet arch a cubin's ELF e_flags SM field names, or None (``rsi_core.edit_suspension.cubin_sm``
    then says which SM)."""
    raw = _elf_sm(data)
    if not raw:
        return None
    arch = _canonical_arch("sm_%d" % raw, alias=True)
    return arch if arch in FLEET_ARCHES else None


def tables_note(arch: str) -> Optional[str]:
    """Why ``arch``'s table and law columns are empty, or None. No other arch's numbers stand in for a
    fleet arch without kbox tables (tma_ring F1)."""
    if arch in KNOWN_ARCHES:
        return None
    return ("no measured kbox tables or timing law for %s (they cover %s): the pipe, "
            "safe-stall and table-hazard columns are empty; the hazard list is the scheduler "
            "of record's verify, from its %s bundle"
            % (arch, ", ".join(sorted(KNOWN_ARCHES)), arch))


# the arch input with no ELF SM is read with, announced
ASSUMED_ARCH = "sm_120a"


def resolve_cubin_arch(explicit: Optional[str], data: bytes, *,
                       need_tables: bool = True, why: Optional[str] = None) -> tuple:
    """(arch, assumed) a cubin-taking SASS tool judges ``data`` with; refuses unknown, never guesses.

    The cubin's ELF SM is the arch; an explicit arch must match it; with neither, ASSUMED_ARCH is used
    and ``assumed`` is True. ``need_tables`` refuses an arch without kbox tables, ``why`` saying what
    the verb needs them for. ValueError on every refusal."""
    raw = _elf_sm(data)
    if refused := advanced_refusal(raw, explicit):
        raise ValueError(refused)
    own = cubin_sm(data)
    if raw and own is None:
        raise ValueError("the cubin's ELF header names SM %d, which is not an arch supported here "
                         "(%s)" % (raw, ", ".join(_FLEET)))
    exp = None
    if explicit:
        exp = _canonical_arch(explicit, alias=True)
        if exp not in FLEET_ARCHES:
            raise ValueError("unknown arch %r -- known: %s"
                             % (explicit, ", ".join(sorted(KNOWN_ARCHES if need_tables
                                                           else FLEET_ARCHES))))
        if own is not None and exp != own:
            # the MCP's parameter is ``arch``, the CLI's --arch
            raise ValueError("arch %r does not match the cubin, which its ELF header says is "
                             "%s; omit arch to use the cubin's own" % (exp, own))
    arch = exp or own or ASSUMED_ARCH
    if need_tables and arch not in KNOWN_ARCHES:
        raise ValueError("%s has no measured kbox tables (they cover %s)%s; kbox sass analyze "
                         "shows what it can for %s"
                         % (arch, ", ".join(sorted(KNOWN_ARCHES)),
                            ": " + why if why else ", which this verb needs", arch))
    return arch, (exp is None and own is None)


def _require_known_arch(arch: str) -> None:
    if why := advanced_refusal(arch):
        raise ValueError(why)
    if arch not in KNOWN_ARCHES:
        raise ValueError("unknown arch %r -- known: %s" % (arch, ", ".join(sorted(KNOWN_ARCHES))))


def _base_of(opcode: str) -> str:
    return opcode.strip().split()[0].split(".")[0].upper() if opcode else ""


def conv_fp64(opcode: str, arch: str = "sm_120a") -> bool:
    return arch not in _CONV_NOT_FP64_ARCHES and _is_conv64(opcode)


def _is_conv64(opcode: str) -> bool:
    base = _base_of(opcode)
    up = opcode.upper()
    # F2FP/I2FP are packed conversions measured on the ALU (1.98); only scalar F2F/F2I/I2F move to fp64.
    if base in ("F2F", "F2I", "I2F") and any(w in up for w in (".F64", ".S64", ".U64")):
        return True
    if base == "FRND" and ".F64" in up:
        return True
    return False


def is_alu64(opcode: str) -> bool:
    base = _base_of(opcode)
    return base in _ALU_LIGHT and any(w in opcode.upper() for w in (".S64", ".U64", ".64"))


# The datacenter parts (B200/B300) have no second dual-issue alu sub-pipe (CROSS_ARCH_FINDINGS #4):
# this family measures half rate there (VIMNMX 1.97 on sm_100a vs 3.87 on sm_120a). FSET/IMNMX are
# included by analogy; IADD is excluded (not body-measurable); B300 MOV/CS2R/VOTE are inferred.
_DATACENTER_ALU_HEAVY = frozenset({"FSEL", "FSET", "FSETP", "ISETP", "VIMNMX", "FMNMX", "IMNMX", "SEL",
                                   "MOV", "CS2R", "VOTE"})


def _sass_isa_root() -> Optional[str]:
    """The sass-isa root, or None when no override is set and no checkout is found (every pipe is then
    unknown); an override that does not prove itself raises. Memoized: pipe_class_of runs it several
    times per row."""
    m = _ROW_MEMO.get()
    if m is not None and "_root" in m:
        return m["_root"]
    root = ts._root()
    if m is not None:
        m["_root"] = root
    return root


def _pipe_catalog(arch: str) -> Optional[dict]:
    """Index of ``arch``'s pipes.json, or None; built as sass-isa timing/resolve.py's catalog() builds
    its own, longest key first. Cached by file identity, looked at again at most every _LAW_STAMP_TTL_S."""
    root = _sass_isa_root()
    if root is None:
        return None
    cache = _session.current().pipe_catalogs
    key = (root, arch)
    path = os.path.join(root, "schemas", arch, "pipes.json")
    hit = cache.get(key)
    import time
    now = time.monotonic()
    if hit is not None and now - hit[2] <= _LAW_STAMP_TTL_S:
        return hit[1]
    ident = _identity.file_sig(path)
    if hit is not None and hit[0] == ident:
        cache[key] = (ident, hit[1], now)
        return hit[1]
    cat = None
    try:
        with open(path) as f:
            raw = _json.load(f)
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict):
        flat = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                flat[k] = v
                for var in v.get("variants") or ():
                    flat.setdefault(var, v)
        roots: dict = {}
        for k, v in flat.items():
            kp = k.split(".")
            basis = (v.get("pipe_provenance") or {}).get("basis")
            # a pipe_control entry keeps its pre-control label for the timing view; catalog_pipe shows
            # ``pipe``
            tpipe = v.get("scheduling_pipe", v.get("pipe")) or None
            tbasis = v.get("scheduling_basis", basis) if "scheduling_pipe" in v else basis
            # an exact-spelling correction: a longer spelling matched to this key reads the replaced
            # label
            sup = v.get("superset") if isinstance(v.get("superset"), dict) else None
            roots.setdefault(kp[0], []).append((frozenset(kp[1:]), k, v.get("pipe") or None, basis,
                                                tpipe, tbasis, sup))
        for lst in roots.values():  # longest first; ties keep file order, like resolve.catalog_entry
            lst.sort(key=lambda t: -len(t[1].split(".")))
        cat = {"roots": roots, "memo": {}}
    cache[key] = (ident, cat, now)
    return cat


def _catalog_hit(opcode: str, arch: str, timing: bool = False) -> tuple:
    """(pipe, basis) of the longest pipes.json key whose modifiers ``opcode`` carries, else its root.
    ``timing`` reads a pipe_control entry's pre-control label, the scheduler's view."""
    cat = _pipe_catalog(arch)
    mnem = opcode.strip().split()[0].upper() if opcode and opcode.strip() else ""
    if cat is None or not mnem:
        return (None, None)
    memo = cat["memo"]
    mk = (mnem, timing)
    if mk in memo:
        return memo[mk]
    parts = mnem.split(".")
    mods = set(parts[1:])
    hit = (None, None)
    for kmods, _k, p, basis, tp, tb, sup in cat["roots"].get(parts[0], ()):
        if kmods <= mods:
            if sup is not None and kmods != mods:
                p = tp = sup.get("pipe") or None
                basis = tb = sup.get("basis")
            hit = (tp, tb) if timing else (p, basis)
            break
    memo[mk] = hit
    return hit


def catalog_pipe(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """The catalog pipe (``pipe_lsu``, ...) of ``opcode`` on ``arch``, or None."""
    return _catalog_hit(opcode, arch)[0]


def catalog_roots(arch: str = "sm_120a") -> frozenset:
    """Every opcode root pipes.json has an entry for on ``arch`` (empty without a catalog)."""
    cat = _pipe_catalog(arch)
    return frozenset(r for r in cat["roots"] if not r.startswith("_")) if cat else frozenset()


_BASE_NAME_RE = _re.compile(rb'"base_name"\s*:\s*"([A-Z0-9_]+)"')


def schema_roots(arch: str) -> Optional[frozenset]:
    """Every opcode root ``arch``'s schema has a variant for, or None when unavailable. The 21 MB schema
    is scanned as bytes (about 20 ms), cached per file identity."""
    cache = _session.current().schema_roots
    root = _sass_isa_root()
    if root is None:
        return None
    path = os.path.join(root, "schemas", arch, "schema.json")
    try:
        st = os.stat(path)
    except OSError:
        return None
    ident = (st.st_size, st.st_mtime_ns)
    hit = cache.get(path)
    if hit is not None and hit[0] == ident:
        return hit[1]
    try:
        with open(path, "rb") as f:
            roots = frozenset(m.decode() for m in _BASE_NAME_RE.findall(f.read()))
    except OSError:
        return None
    if not roots:
        return None  # not a schema this scan understands: say nothing
    cache[path] = (ident, roots)
    return roots


def absent_from_schema(opcode: str, arch: str) -> Optional[dict]:
    """``{"root", "nearest"}`` when ``opcode``'s root is not in ``arch``'s schema (FFMA2 on sm_120a),
    else None. A width-suffixed root's scalar stem leads ``nearest`` (FFMA2 -> FFMA)."""
    root = _mnemonic_of(_re.sub(r"^\s*@!?U?P[T\d]+\s+", "", opcode or "", flags=_re.I)).split(".")[0]
    roots = schema_roots(arch)
    if not root or roots is None or root in roots:
        return None
    import difflib
    near = difflib.get_close_matches(root, sorted(roots), n=4, cutoff=0.6)
    stem = root.rstrip("0123456789")
    if stem != root and stem in roots:
        near = [stem] + [r for r in near if r != stem][:3]
    return {"root": root, "nearest": near}


def not_in_schema_message(opcode: str, arch: str, absent: dict) -> str:
    """The refusal ``lookup`` gives for an opcode ``absent_from_schema`` found."""
    near = absent["nearest"]
    return ("%s is not an %s opcode: the %s schema (every form this repo decodes and assembles "
            "for %s) has no %s, so no pipe or stall data describes it%s"
            % (opcode.strip(), arch, arch, arch, absent["root"],
               "; nearest real forms: %s" % ", ".join(near) if near else ""))


def pipe_class_of(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """Pipe class of an opcode on ``arch`` (e.g. 'fma_dual', 'fp64'), or None if unknown.

    The family is the catalog's; kbox's rate lists pick the class within fma and alu. None keeps the
    compiler's stall: no catalog entry or pipe, or a control op with no throughput interval."""
    base = _base_of(opcode)
    if base in _CONTROL_NO_PIPE:
        # pipes.json labels branches pipe_cbu for scheduling; the throughput model has no interval for
        # them
        return None
    pipe, basis = _catalog_hit(opcode, arch, timing=True)
    if not pipe or basis == "no-issue":
        # no-issue: NCU counts no issue on any pipe (sm_103a LDCU, DEPBAR, VOTEU), so no interval to set
        return None
    fam = _CATALOG_FAMILY.get(pipe) or (pipe[5:] if pipe.startswith("pipe_") else pipe)
    if (fam == "fp64" and basis != "measured" and arch in _CONV_NOT_FP64_ARCHES and _is_conv64(opcode)):
        # the measured sm_100a exception (_CONV_NOT_FP64_ARCHES); a measured catalog label wins
        return "xu"
    if fam in ("fma", "fma_heavy"):
        # a .WIDE/.HI 64-bit-result IMAD halves throughput again
        if base in ("IMAD", "IMUL") and (".WIDE" in opcode or ".HI" in opcode):
            return "fma_wide"
        if fam == "fma_heavy":
            return "fma_heavy"
        return "fma_dual" if base in _FMA_DUAL else "fma_packed"
    if fam == "alu":
        if base not in _ALU_LIGHT or is_alu64(opcode):  # 64-bit integer ALU: half rate
            return "alu_heavy"
        # The datacenter has no second alu_light sub-pipe, so this family must be alu_heavy there or
        # arch_stall under-predicts the unmeasured members (stall 1 vs 2).
        if arch in ("sm_100a", "sm_103a") and base in _DATACENTER_ALU_HEAVY:
            return "alu_heavy"
        return "alu_light"
    return fam


# Control and no-op opcodes with no execution pipe: measured for BRA/NOP/PMTRIG (393k branches, ~0 on
# every pipe counter), structural for the rest. pipes.json labels most pipe_cbu; pipe_class_of still
# answers None so an editor keeps the compiler's stall.
_CONTROL_NO_PIPE = frozenset({
    "BRA", "JMP", "BRX", "BRXU", "JMX", "JMXU", "EXIT", "PREEXIT", "RET", "CALL", "BREAK", "BPT",
    "NOP", "PMTRIG", "KILL",
})


def control_no_pipe(opcode: str) -> bool:
    """A known control/no-op opcode with no throughput pipe: an editor leaves the compiler's stall."""
    base = _base_of(opcode)
    return base in _CONTROL_NO_PIPE


# The measured tables are JSON data written by sass_pipeline/gen_*_table.py and found by the
# package's one data resolver. A missing or broken file degrades to {} (every consumer falls back
# to its heuristic), with a warning that names the file and the reason.
def _load_table(fname: str, key: str) -> dict:
    try:
        with open(_data_files.data_path(fname)) as f:
            return _json.load(f).get(key) or {}
    except Exception as e:
        _warnings.warn(
            "kernelbox silicon table %s unreadable (%s: %s) — %s degrades to "
            "heuristic fallbacks (class latencies WITHOUT the mined "
            "pair-floor/stall corrections)" % (fname, type(e).__name__, e, key),
            RuntimeWarning, stacklevel=2)
        return {}


# per-opcode measured stall and canonical peak (warp-inst/SM/cy), keyed by arch
_MEASURED_STALL_BY_ARCH = _load_table("stall_table.json", "STALL_BY_ARCH")
_MEASURED_PEAK_BY_ARCH = _load_table("stall_table.json", "PEAK_BY_ARCH")


# Variable-latency producers: the roots verify_barriers.arch_rule_sets(arch)[1] protects with a write
# scoreboard, so no stall count is safe and safe_stall answers None (test_sass_lookup_safety.py keeps
# this in lockstep). SULD/SUATOM joined with D98.
_SB_COMMON = frozenset((
    "LDG LD LDL LDC LDCU LDGMC S2R S2UR ATOM ATOMG ATOMS ATOMCAS REDUX MATCH FCHK MUFU I2F F2I "
    "F2F SHFL LDS LDSM LDTM POPC FLO CCTL QSPC B2R BREV TEX TLD TLD4 TMML TXD TXQ MOVM FRND "
    "SYNCS CLMAD DMMA SULD SUATOM").split())
_SB_FP64 = frozenset("DADD DMUL DFMA DSETP".split())  # fp64 is fixed-latency on sm_100a only
_SCOREBOARD_ROOTS = {
    "sm_120a": _SB_COMMON | _SB_FP64, "sm_100a": _SB_COMMON | {"IMMA"},
    "sm_103a": _SB_COMMON | _SB_FP64 | {"IMMA"},
}

# Record corrections: measured values that override the per-root tables, each citing its sealed
# record. An undotted key matches every spelling of the root; a dotted key exactly that mnemonic.
_RECORD_PEAK = {
    "sm_103a": {
        "MUFU.EX2": (1.0, "A:E0338 sm_103a@B300: MUFU.EX2 issues at 4.00 cy/op (the MUFU family 8.00)"),
        # the int8 cripple, timed for these two spellings only
        "IMMA.16816.S8.S8": (4.0 / 65.3, "A:E0034 sm_103a@B300: IMMA.16816.S8.S8 issues at 65.3 cy/op"),
        "IMMA.16832.S8.S8": (4.0 / 65.0, "A:E0388 sm_103a@B300: independent IMMA.16832.S8.S8 "
                                         "streams issue at 65.0 cy/op (A:E0034: 65.6)"),
    },
}
# self-dependent latency of a fixed-latency producer the latency table lacks
_RECORD_LATENCY = {
    arch: {"HMMA.16816.F32": (15, "A:E0392 %s: same-accumulator D->C revisit reads one "
                                  "generation stale at stalls 1-14, fresh at 15" % gpu)}
    for arch, gpu in (("sm_100a", "sm_100a@B200"), ("sm_103a", "sm_103a@B300"))
}
# first elapsed cycle count at which a dependent read of a variable-latency result, with no wait,
# measured fresh (the scheduler of record still requires the scoreboard)
_FRESH_ELAPSED = {
    "sm_103a": {
        **{m: (16, "A:E0338 sm_103a@B300: stale at 15, fresh at 16")
           for m in ("MUFU.RCP", "MUFU.SQRT", "MUFU.RSQ", "MUFU.LG2", "MUFU.SIN", "POPC")},
        "MUFU.EX2": (12, "A:E0338 sm_103a@B300: stale at 10, fresh at 12 (11 untested)"),
        "DADD": (40, "A:E0420 sm_103a@B300: stale at 36, fresh at 40"),
        "DMUL": (40, "A:E0420 sm_103a@B300: stale at 36, fresh at 40"),
        "DFMA": (46, "A:E0420 sm_103a@B300: stale at 44, fresh at 46"),
    },
    "sm_120a": {
        "DADD": (42, "A:E0420 sm_120a@RTX-PRO-6000: stale at 40, fresh at 42"),
        "DMUL": (42, "A:E0420 sm_120a@RTX-PRO-6000: stale at 40, fresh at 42"),
        "DFMA": (46, "A:E0420 sm_120a@RTX-PRO-6000: stale at 44, fresh at 46"),
    },
}


# Guard-read distance of a 64-bit predicate producer (an ISETP .S64/.U64 compare, or an IADD.64
# carry-out): the latency table's ISETP row is the 32-bit compare's 13. The width rule is the law's.
_PRED64_GUARD = {
    "sm_120a": (14, "sm_120a@RTX-PRO-6000 CONFIRMED: a guard reads a 64-bit compare's or an "
                    "IADD.64 carry-out's predicate at 14 cycles (a 32-bit compare's at 13): "
                    "timing law predicate.guard64"),
}
_PRED_OPERAND = _re.compile(r"^U?P[0-6]$", _re.I)
# a data read of that predicate (timing law predicate.data64); a guard reader reads at the guard distance
_PRED64_DATA = {"sm_120a": 6}
_GUARD_READERS = frozenset(("VOTE", "VOTEU", "DSETP", "BRA", "EXIT", "LDGSTS"))


def _pred64_guard(opcode: str, arch: str):
    """(value, evidence) when ``opcode`` writes a 64-bit predicate a guard may read, else None. An
    IADD.64 counts when its operands are unknown or its second operand is a predicate."""
    rec = _PRED64_GUARD.get(arch)
    if rec is None:
        return None
    q = strip_pred(opcode or "").replace(";", " ").strip()
    parts = _mnemonic_of(q).split(".")
    if not {"64", "S64", "U64"} & set(parts[1:]):
        return None
    if parts[0] == "ISETP":
        return rec
    if parts[0] == "IADD":
        toks = q.split(None, 1)
        if len(toks) < 2:
            return rec
        ops = [t.strip() for t in toks[1].split(",")]
        return rec if len(ops) > 1 and _PRED_OPERAND.match(ops[1]) else None
    return None


# Warp MMA on sm_120a: a fixed-latency result with no scoreboard, landing by row-half. The needs come
# from the timing law's contract first; these silicon tables are lower bounds for rows the law has
# no contract for (HMMA F32 D0/D1: contract 28, observed 20). acc type -> (D0/D1, D2/D3, D width).
_MMA_ROOTS = frozenset({"HMMA", "IMMA", "QMMA", "OMMA"})
_MMA_RESULT = {
    "sm_120a": {"F32": (20, 28, 4), "S32": (18, 26, 4), "F16": (28, 28, 2), None: (28, 28, 4)},
}
# overwriting a D register in flight (WAW), rows 0-7 / 8-15: observed only, no contract
_MMA_WAW = {"sm_120a": {"F32": (14, 22), "S32": (12, 20), "F16": (22, 22), None: (22, 22)}}
# fallback: an MMA reading the result as its A or B (F32 27, IMMA 25; others unmeasured)
_MMA_D_TO_AB = {"sm_120a": {"F32": 27, "S32": 25, "F16": None, None: None}}
# fallback where nothing covers an MMA -> MMA read: the landing time, a lower bound; a read below
# the spacing ptxas gives gets an "unmeasured" advisory (analysis/sm120/tensor/README.md)
_MMA_AB_VENDOR = {"sm_120a": 29}
# fallback: an F16 accumulate chain observed at 23; F32/S32 chains interlock (NVIDIA's contract is 29)
_MMA_F16_CHAIN = {"sm_120a": 23}
# Silicon holds the next MMA 16 cycles, but NVIDIA's words rely on 11 (ptxas's pacing,
# predict_stall.mma_interval): the smaller is the safe bound.
_MMA_INTERVAL = {"sm_120a": 11}
_MMA_EVIDENCE = {
    "sm_120a": ("sm_120a@RTX-PRO-6000 silicon (July tables, no timing-law contract here): warp MMA "
                "results are fixed latency with no scoreboard; D0/D1 observed at 20, D2/D3 at 28 "
                "(IMMA 18 / 26, F16 accumulators 28 / 28), lower bounds only"),
}


def _mma_contract_evidence(rec: dict) -> str:
    c = ts.mma_cycles(rec) or {}
    o = c.get("observed") or {}
    return ("%s: NVIDIA's contract D0/D1 %s, D2/D3 %s, C chain %s, D as A/B %s cycles; silicon "
            "observed %s / %s / %s (%s)"
            % (rec.get("source"), c.get("rows_0_7"), c.get("rows_8_15"), c.get("chain"),
               c.get("to_mma_ab"), o.get("rows_0_7"), o.get("rows_8_15"), o.get("chain"),
               ts.UNSAFE_NOTE))


def _mma_result(opcode: str, arch: str):
    rows = _MMA_RESULT.get(arch)
    mn = _mnemonic_of(opcode)
    if rows is None or mn.split(".")[0] not in _MMA_ROOTS:
        return None
    acc = ts._mma_acc(mn)
    lo, hi, width = rows[acc]
    return lo, hi, width, acc


def _mnemonic_of(opcode: str) -> str:
    toks = strip_pred(opcode or "").replace(";", " ").split()
    return toks[0].upper() if toks else ""


def _record(table: dict, opcode: str, arch: str):
    rows = table.get(arch) or {}
    mn = _mnemonic_of(opcode)
    rec = rows.get(mn)
    return rec if rec is not None else rows.get(mn.split(".")[0])


def is_scoreboard_producer(opcode: str, arch: str = "sm_120a") -> bool:
    """Whether ``opcode`` is a variable-latency producer on ``arch``: no stall count makes a dependent
    read safe."""
    return _base_of(strip_pred(opcode or "")) in _SCOREBOARD_ROOTS.get(arch, frozenset())


def throughput_basis(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """Where op_peak and arch_stall take ``opcode``'s rate: LAW_BASIS, TABLE_BASIS (kbox's measured table
    or a record), CLASS_BASIS (a pipe-class rate), or None (no rate)."""
    if control_no_pipe(strip_pred(opcode or "")):
        return None
    if law_rate_applies(opcode, arch):
        return LAW_BASIS
    if pipe_class_of(opcode, arch) is None:
        return None
    return TABLE_BASIS if stall_measured(opcode, arch) else CLASS_BASIS


def law_rate_applies(opcode: str, arch: str = "sm_120a") -> bool:
    """Whether the timing law's rate is the default: its interval is a measurement, or it lowers neither
    kbox's peak nor its stall (an inferred value never lowers a default)."""
    return _memoized("law_rate_applies", (opcode, arch), lambda: _law_rate_applies(opcode, arch))


def _law_rate_applies(opcode: str, arch: str) -> bool:
    if law_peak(opcode, arch) is None:
        return False
    if law_interval_status(opcode, arch) in _LAW_MEASURED:
        return True
    li = law_interval(opcode, arch)
    tp, tst = _table_op_peak(opcode, arch), _table_arch_stall(opcode, arch)
    if tp and li < 4.0 / tp - 1e-9:
        return False  # a faster rate than kbox's: unmeasured, kept off
    if tst is not None and max(1, min(15, _math.ceil(li - 1e-9))) < tst:
        return False  # a smaller stall than kbox's: unmeasured, kept off
    return True


def law_rate_info(opcode: str, arch: str = "sm_120a") -> Optional[dict]:
    """The law's rate where it is not the default, as information only; else None."""
    if law_peak(opcode, arch) is None or law_rate_applies(opcode, arch):
        return None
    li = law_interval(opcode, arch)
    return {"throughput_stall": max(1, min(15, _math.ceil(li - 1e-9))),
            "issue_interval_cy": round(float(li), 2), "peak": law_peak(opcode, arch)["value"],
            "status": law_interval_status(opcode, arch)}


def op_peak(opcode: str, arch: str = "sm_120a") -> Optional[float]:
    """Peak issue rate (warp-inst/SM/cy) of ``opcode`` on ``arch``: the law's where it applies, else
    kbox's."""
    if throughput_basis(opcode, arch) == LAW_BASIS:
        return law_peak(opcode, arch)["value"]
    return _table_op_peak(opcode, arch)


def _table_op_peak(opcode: str, arch: str = "sm_120a") -> Optional[float]:
    cls = pipe_class_of(opcode, arch)
    if cls is None:
        return None
    rec = _record(_RECORD_PEAK, opcode, arch)
    if rec is not None:
        return rec[0]
    base = _base_of(opcode)
    # a modifier that changes the class (IMAD.WIDE, an .F64 conversion) makes the per-base peak wrong
    if cls != pipe_class_of(base, arch):
        if arch in _CONV_NOT_FP64_ARCHES and _is_conv64(opcode):
            # the measured xu rate on sm_100a, whatever pipe the catalog names
            return _pipe_peak("xu", arch)
        return _pipe_peak(cls, arch)
    p = _MEASURED_PEAK_BY_ARCH.get(arch, {}).get(base)
    return p if p is not None else _pipe_peak(cls, arch)


def arch_stall(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    """Same-pipe back-to-back stall [1,15] for ``opcode``: ceil(the law's issue interval) where it
    applies, else kbox's table. None if nothing knows the opcode (the caller keeps its stall)."""
    if throughput_basis(opcode, arch) == LAW_BASIS:
        # 4 / peak carries float noise (4 / 0.5 = 8.000000001)
        return max(1, min(15, _math.ceil(law_interval(opcode, arch) - 1e-9)))
    return _table_arch_stall(opcode, arch)


def _table_arch_stall(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    base = _base_of(opcode)
    rec = _record(_RECORD_PEAK, opcode, arch) if pipe_class_of(opcode, arch) else None
    if rec is not None:  # a measured spelling-level rate (MUFU.EX2 on sm_103a)
        return max(1, min(15, _math.ceil(4.0 / rec[0])))
    # result width first: .WIDE/.HI halves throughput
    if base in ("IMAD", "IMUL") and (".WIDE" in opcode or ".HI" in opcode):
        return 4
    if conv_fp64(opcode, arch):  # 64-bit conversion -> fp64 (sm_120a); the base table has the xu form
        return 15
    if is_alu64(opcode):  # the per-base table has only the 32-bit max
        p = _pipe_peak("alu_heavy", arch)
        return max(1, min(15, _math.ceil(4.0 / p))) if p else None
    measured = _MEASURED_STALL_BY_ARCH.get(arch, {})
    if base in measured:
        return measured[base]
    cls = pipe_class_of(opcode, arch)
    peak = _pipe_peak(cls, arch) if cls else None
    if not peak:
        return None
    return max(1, min(15, _math.ceil(4.0 / peak)))


def stall_measured(opcode: str, arch: str) -> bool:
    base = _base_of(opcode)
    if _record(_RECORD_PEAK, opcode, arch) is not None:
        return True
    return bool(base) and base in _MEASURED_STALL_BY_ARCH.get(arch, {})


# measured dependent-issue latency as a safe stall, by arch
_LATENCY_STALL_BY_ARCH = _load_table("latency_table.json", "LATENCY_STALL_BY_ARCH")
# measured sub-pipeline split per pipe class: informational, never a stall input
_SUBPIPE_BY_ARCH = _load_table("subpipe_table.json", "SUBPIPE_BY_ARCH")


def pipeline_split(pipe_class: str, arch: str = "sm_120a") -> Optional[dict]:
    """The measured sub-pipeline split of a pipe class, or None; informational only. Other arches inherit
    sm_120a's split (sm_100a's fma frac 0.498 shows the same 50/50 structure)."""
    if not pipe_class:
        return None
    def _lookup(a):
        t = _SUBPIPE_BY_ARCH.get(a, {})
        return t.get(pipe_class) or t.get(pipe_class.split("_")[0])
    return _lookup(arch) or (_lookup("sm_120a") if arch != "sm_120a" else None)


# B200 and B300 differ by silicon here (fp64 8 vs ~48; XU release 17 vs 18), so arch_latency never
# fills one from the other, only from sm_120a.
_DC_NO_CROSS_FILL = frozenset({"fp64", "xu"})
LATENCY_OWN = "kbox table"
LATENCY_SIBLING = "kbox table of the other datacenter arch"
LATENCY_XARCH = "kbox %s table (cross-arch estimate)"
LATENCY_SM120 = LATENCY_XARCH % "sm_120a"
# Donors for an arch outside the measured pair: the larger answer. sm_103a matches A100/L4/H100 on 3
# of E0558's 4 producer classes where sm_120a matches none (FFMA -> MOV: 4 under-stalls their 5).
_XARCH_DONORS = ("sm_103a", "sm_120a")
_XARCH_LABELS = frozenset(LATENCY_XARCH % a for a in _XARCH_DONORS)
LATENCY_CONV64 = "fp64 tier of the kbox table (a 64-bit conversion routed to fp64 as on sm_120a)"


def arch_latency(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    """Safe dependent stall [1,15] = ceil(measured dependent-issue latency), for a next row that may read
    the result; arch_stall is the throughput interval, which under-stalls a dependent reader.

    Without ``arch``'s own entry it takes the larger of the other datacenter arch's table (not for
    fp64/XU) and sm_120a's; other arches take the larger of _XARCH_DONORS. A cross-arch value is an
    estimate (arch_latency_estimated). The timing law is not a fallback here: its value is an
    observation, which safe_stall weighs on its own."""
    return _arch_latency_src(opcode, arch)[0]


def arch_latency_source(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """Whose number arch_latency is (LATENCY_OWN, LATENCY_CONV64, LATENCY_SIBLING, LATENCY_XARCH), or
    None."""
    return _arch_latency_src(opcode, arch)[1]


def _arch_latency_src(opcode: str, arch: str):
    return _memoized("arch_latency", (opcode, arch), lambda: _arch_latency_src_uncached(opcode, arch))


def _arch_latency_src_uncached(opcode: str, arch: str):
    base = _base_of(opcode)
    if conv_fp64(opcode, arch):  # 64-bit conversion -> fp64 tier (sm_120a); arch-gated for sm_100a
        # the routing is sm_120a's finding: own only where the arch's table measured the conversion
        v = _LATENCY_STALL_BY_ARCH.get(arch, {}).get("DFMA", 15)
        own = arch == "sm_120a" or base in _LATENCY_STALL_BY_ARCH.get(arch, {})
        return v, LATENCY_OWN if own else LATENCY_CONV64
    v = _LATENCY_STALL_BY_ARCH.get(arch, {}).get(base)
    if v is not None:
        return v, LATENCY_OWN
    if arch == "sm_120a":
        return None, None
    return _cross_arch_latency(opcode, arch)


def _cross_arch_latency(opcode: str, arch: str):
    base = _base_of(opcode)
    cands = []
    if arch not in _DC_ARCHES:
        for donor in _XARCH_DONORS:
            v = (arch_latency(opcode, donor) if donor == "sm_120a"
                 else _LATENCY_STALL_BY_ARCH.get(donor, {}).get(base))
            if v is not None:
                cands.append((v, LATENCY_XARCH % donor))
        return max(cands, key=lambda c: c[0]) if cands else (None, None)
    cls = pipe_class_of(opcode, arch)
    fam = cls.split("_")[0] if cls else None
    # an unknown family may be fp64 or XU: no sibling fill without the catalog's answer
    if fam is not None and fam not in _DC_NO_CROSS_FILL:
        for sib in _DC_ARCHES:
            if sib != arch and base in _LATENCY_STALL_BY_ARCH.get(sib, {}):
                cands.append((_LATENCY_STALL_BY_ARCH[sib][base], "%s %s" % (LATENCY_SIBLING, sib)))
    v120 = arch_latency(opcode, "sm_120a")
    if v120 is not None:
        cands.append((v120, LATENCY_SM120))
    if not cands:
        return None, None
    return max(cands, key=lambda c: c[0])


def arch_latency_estimated(opcode: str, arch: str = "sm_120a") -> bool:
    """Whether arch_latency comes from another arch's table: the editor flags the stall as an estimate."""
    if arch == "sm_120a" or not opcode:
        return False
    src = arch_latency_source(opcode, arch)
    return (src == LATENCY_CONV64 or bool(src) and (src.startswith(LATENCY_SIBLING)
                                                    or src in _XARCH_LABELS))


# Operand- or width-dependent throughput: arch_stall reports the peak form, and these run slower in
# the noted form.
_OPERAND_DEPENDENT = {
    "SEL": "register operands run full-rate (this stall); an IMMEDIATE operand is ~2x slower (stall ~2)",
    "LDSM": "matrix-load on a special datapath — slower than the generic lsu issue rate",
}
# Opcodes slower in one qualified form: (qualifier, how much slower). The note names the row's
# own qualifier, or the opcode family for a bare opcode, and says nothing on a row whose
# qualifiers leave it out (an LDG.E.CONSTANT carries no .STRONG).
_SLOW_FORM = {
    "STS": ("128", "(a 16-byte store) issues ~2x slower than .32/.64 (stall ~15 vs ~8)"),
    "LDG": ("STRONG", "(a memory-ordering qualifier) issues slower than the default scope"),
}


def operand_dependent_note(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """A caveat when ``opcode``'s throughput depends on operands (arch_stall is then a best case), else
    None."""
    base = _base_of(opcode)
    if base not in _SLOW_FORM:
        return _OPERAND_DEPENDENT.get(base)
    qual, slower = _SLOW_FORM[base]
    words = opcode.split()
    mods = words[0].upper().split(".")[1:]
    if qual in mods:
        return f"this .{qual} form {slower}"
    # only a lookup of the opcode alone (no qualifiers, no operands) asks about the family: a
    # row such as STS [R5], R2 is the default form, which runs at this stall
    return f"a .{qual} form of {base} {slower}" if len(words) == 1 and not mods else None


# corpus-mined per-pipe-pair dependent-stall floors: never tighter than ptxas ever emitted
# (gen_pair_floors.py)
_PAIR_FLOOR_BY_ARCH = _load_table("pair_floors.json", "PAIR_FLOOR_BY_ARCH")

# The arches kbox has measured tables for. An unknown arch must fail loudly, never fall back to
# sm_120a; a lost table file narrows this, fail closed.
KNOWN_ARCHES = (FLEET_ARCHES & frozenset(_MEASURED_STALL_BY_ARCH)
                & frozenset(_LATENCY_STALL_BY_ARCH) & frozenset(_PAIR_FLOOR_BY_ARCH))
# built once: cross_arch_note iterates it per row
_DC_ARCHES = tuple(sorted(KNOWN_ARCHES - {"sm_120a"}))
# The packed FMA ops forward in the FMA domain like IMAD: an ALU reader needs 5 cycles on sm_120a
# (timing law, CONFIRMED). With no row the bare class latency 4 passed HFMA2 -> IADD3 at stall 4.
_FLOOR_ROW = {"fma_packed": "fma_heavy"}


def _floor_row(cls: Optional[str]) -> Optional[str]:
    return _FLOOR_ROW.get(cls, cls)


def pair_latency(producer: str, consumer: Optional[str] = None, arch: str = "sm_120a") -> Optional[int]:
    """Dependent stall for a producer feeding a specific consumer.

    The class latency is same-pipe truth; cross-pipe pairs can need more (LOP3 -> FMUL is stale at 4,
    exact at 5 on silicon), so the mined pair floor raises it. An unknown consumer or unmined cell
    takes the worst floor of the producer's row; an unknown producer the worst into the consumer's
    class, so a missing pipe catalog never lowers the answer. None without a measured latency."""
    lat = arch_latency(producer, arch)
    if lat is None:
        return None
    return _pair_floor(producer, consumer, arch, lat)


def _pair_floor(producer: str, consumer: Optional[str], arch: str, lat: int) -> int:
    return max(lat, _mined_floor(producer, consumer, arch))


def _mined_floor(producer: str, consumer: Optional[str], arch: str) -> int:
    return _memoized("mined_floor", (producer, consumer, arch),
                     lambda: _mined_floor_uncached(producer, consumer, arch))


def _mined_floor_uncached(producer: str, consumer: Optional[str], arch: str) -> int:
    floors = _PAIR_FLOOR_BY_ARCH.get(arch) or _PAIR_FLOOR_BY_ARCH.get("sm_120a") or {}
    p = _floor_row(pipe_class_of(producer, arch))
    if not p:
        # An unclassifiable producer once dropped the mined floor (LOP3.LUT 6 -> 4 without a catalog):
        # take the worst floor into the consumer's class across arches, else the worst cell.
        c = pipe_class_of(consumer, arch) if consumer is not None else None
        cells = [(k, v) for arch_rows in _PAIR_FLOOR_BY_ARCH.values() for k, v in arch_rows.items()]
        into = [v for k, v in cells if c and k.endswith(">" + c)]
        return max([0] + (into or [v for _k, v in cells]))
    if consumer is not None:
        c = _floor_row(pipe_class_of(consumer, arch))
        f = floors.get("%s>%s" % (p, c)) if c else None
        if f is not None:
            return f
        # an unclassifiable consumer must not get a weaker stall than consumer=None gets
    # per-arch rows differ by corpus coverage, not silicon: the union keeps the answer stable
    worst = [v for arch_rows in _PAIR_FLOOR_BY_ARCH.values()
             for k, v in arch_rows.items() if k.startswith(p + ">")]
    return max([0] + worst)


def dependent_latency_basis(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """Where dependent_latency takes its number: LAW_BASIS, TABLE_BASIS, or None."""
    if _law_dependent_applies(opcode, arch):
        return LAW_BASIS
    if _table_dependent_latency(opcode, arch) is not None:
        return TABLE_BASIS
    return None


def _table_dependent_latency(opcode: str, arch: str) -> Optional[int]:
    rec = _record(_RECORD_LATENCY, opcode, arch)
    lat = rec[0] if rec is not None else arch_latency(opcode, arch)
    g = _pred64_guard(opcode, arch)
    return max(lat or 0, g[0]) if g is not None else lat


def _law_dependent_applies(opcode: str, arch: str) -> bool:
    lw = law_dependent_latency(opcode, arch)
    if lw is None:
        return False
    if lw["status"] in _LAW_MEASURED or lw["status"] == "contract":
        return True
    t = _table_dependent_latency(opcode, arch)
    return t is None or lw["value"] >= t


def law_dependent_info(opcode: str, arch: str = "sm_120a") -> Optional[dict]:
    """The law's dependent latency where it is not the default (an unmeasured value below kbox's); else
    None."""
    lw = law_dependent_latency(opcode, arch)
    if lw is None or _law_dependent_applies(opcode, arch):
        return None
    return {"value": lw["value"], "status": lw["status"], "field": lw["name"]}


def dependent_latency(opcode: str, arch: str) -> Optional[int]:
    if _law_dependent_applies(opcode, arch):
        lat = law_dependent_latency(opcode, arch)["value"]
        g = _pred64_guard(opcode, arch)
        return max(lat, g[0]) if g is not None else lat
    return _table_dependent_latency(opcode, arch)


def _table_safe_stall_basis(opcode: str, arch: str = "sm_120a") -> str:
    opcode = strip_pred(opcode or "")
    if control_no_pipe(opcode):
        return "control"
    if is_scoreboard_producer(opcode, arch):
        return "scoreboard"
    if _mma_result(opcode, arch) is not None:
        return "fixed-over-15"
    return "latency" if _table_dependent_latency(opcode, arch) is not None else "no-data"


def _table_safe_stall(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    opcode = strip_pred(opcode or "")
    if _table_safe_stall_basis(opcode, arch) != "latency":
        return None
    lat = pair_latency(opcode, None, arch)
    rec = _record(_RECORD_LATENCY, opcode, arch)
    if rec is not None:
        lat = max(rec[0], lat or 0)
    g = _pred64_guard(opcode, arch)
    if g is not None:
        lat = max(g[0], lat or 0)
    # a law rate below the table's own stall never lowers this fallback
    thrs = [t for t in (_table_arch_stall(opcode, arch), arch_stall(opcode, arch)) if t is not None]
    return max([lat] + thrs) if thrs else lat


def safe_stall_source(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """Whose number safe_stall is: ``contract``, ``law``, ``law+tables`` or ``tables``; None without one."""
    return _merged_safe_stall(opcode, arch)["safe_stall_source"]


_REG_TOKEN = _re.compile(r"(?<![\w.])(U?[RP](?:\d+|Z|T)|SR_\w+)(?![\w])", _re.I)


def _law_text(text: str) -> str:
    """the timing law reads a lower-case ``p0`` as no predicate, so register names are upper-cased"""
    t = _re.sub(r"^\s*@!?U?P(?:\d+|T)\s+", "", text or "", count=1, flags=_re.I).strip()
    parts = t.split(None, 1)
    if not parts:
        return ""
    return parts[0].upper() + ("" if len(parts) == 1 else
                               " " + _REG_TOKEN.sub(lambda m: m.group(1).upper(), parts[1]))


_NUMREG = _re.compile(r"(?<![\w.])(U?R)\d+\b")
_HEX_IMM = _re.compile(r"(?<![\w.])-?0x[0-9a-fA-F]+\b")
_LABEL = _re.compile(r"`\([^)]*\)")


def _form_text(text: str) -> str:
    """A row reduced to its form (register numbers 0, hex immediates 0x1, one label name): records read
    operand kinds, never numbers, so a kernel's thousands of texts share a few hundred forms."""
    t = _law_text(text)
    return _LABEL.sub("`(L)", _HEX_IMM.sub("0x1", _NUMREG.sub(lambda m: m.group(1) + "0", t)))


def _law_digest() -> Optional[str]:
    R = ts.resolver()
    return R.law_digest() if R is not None else None


def _pipe_catalog_ident(arch: str):
    """The stat of the pipes.json :func:`_pipe_catalog` serves now (it re-reads at most every
    _LAW_STAMP_TTL_S)."""
    _pipe_catalog(arch)
    root = _sass_isa_root()
    hit = _session.current().pipe_catalogs.get((root, arch)) if root is not None else None
    return hit[0] if hit is not None else None


def _merged_inputs(arch: str) -> tuple:
    """Everything the merged answer reads besides the form, by the stamps its readers serve under: the
    timing record's law digest and contract floors (ts.record keys on both), and the law rows and the
    pipe catalog the July-table fallback reads (_law_ctx's stamp, _pipe_catalog's stat). Named once per
    analysis call."""
    def inputs():
        ctx = _law_ctx(arch)
        return (_law_digest(), ts.contract_ident(), ctx[2] if ctx is not None else None,
                _pipe_catalog_ident(arch))
    return _memoized("merged_inputs", (arch,), inputs)


def _merged_safe_stall(opcode: str, arch: str) -> dict:
    """ts.merge_safe_stall over the timing record and the July tables: the rule lookup and analyze share."""
    q = _form_text(opcode)
    key = ("analyze.merged", _merged_inputs(arch), arch, q)
    m = _session.current().timing_memo
    if key not in m:
        _session.memo_put(m, key, ts.merge_safe_stall(ts.record(arch, q), _table_safe_stall(q, arch),
                                                      _table_safe_stall_basis(q, arch)), cap=ts._MEMO_CAP)
    return m[key]


def law_worst_floor(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    """The timing law's worst-reader floor for ``opcode`` (the contract, else an observation), or None."""
    return (ts.record(arch, _form_text(opcode)).get("worst") or {}).get("floor")


def safe_stall_basis(opcode: str, arch: str = "sm_120a") -> str:
    """What safe_stall stands on: ``latency`` (a number), ``scoreboard`` (a variable-latency producer),
    ``contract-unknown`` (an observation is a need, not a proof of safety), ``no-data``, ``control``,
    or ``fixed-over-15`` (a warp MMA: the stalls to the reader must sum to ``mma_result_cycles``)."""
    return _merged_safe_stall(opcode, arch)["safe_stall_basis"]


def safe_stall(opcode: str, arch: str = "sm_120a") -> Optional[int]:
    """The stall for a single-instruction edit with unknown downstream dependency: NVIDIA's contract
    where the law carries one, else the July tables' pair-safe latency raised to the law's observed
    floor. None when no stall count is safe (safe_stall_basis says why)."""
    return _merged_safe_stall(opcode, arch)["safe_stall"]


def safe_stall_exceptions(opcode: str, arch: str = "sm_120a") -> list:
    """The readers safe_stall does not cover (CS2R -> STG 13 over CS2R's 7 on sm_120a), largest first:
    [{field, floor, spacing}]."""
    ss = safe_stall(opcode, arch)
    if ss is None:
        return []
    rec = ts.record(arch, _law_text(strip_pred(opcode)))
    return [{"field": e["field"], "floor": e["floor"], "spacing": e.get("spacing")}
            for e in rec.get("exceptions") or () if e["floor"] > ss]


def cross_arch_note(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    """A caveat when ``opcode`` behaves differently on ``arch`` than on sm_120a; memoized per call."""
    return _memoized("cross_arch", (opcode, arch), lambda: _cross_arch_note(opcode, arch))


def _rate_label(opcode: str, arch: str) -> str:
    b = throughput_basis(opcode, arch)
    if b == LAW_BASIS:
        return "timing law, %s" % ("measured" if throughput_measured(opcode, arch)
                                   else law_interval_status(opcode, arch) or "unknown status")
    if b == TABLE_BASIS:
        return "kbox table, %s" % ("measured" if stall_measured(opcode, arch) else "derived")
    return "kbox pipe-class default"


def _cross_arch_note(opcode: str, arch: str = "sm_120a") -> Optional[str]:
    if not opcode:
        return None
    if arch == "sm_120a":
        # From the sm_120a baseline, name the datacenter arches where the op differs, so a default-arch
        # lookup while editing B200/B300 code still warns.
        dc = []
        for a in _DC_ARCHES:  # derived from KNOWN_ARCHES: a new measured arch is compared automatically
            n = cross_arch_note(opcode, a)
            if n and n.startswith("DIFFERS"):
                dc.append("%s [%s]" % (a, n.split("— ", 1)[1]))
        return "arch-sensitive on datacenter — " + "; ".join(dc) if dc else None
    pc, s = pipe_class_of(opcode, arch), arch_stall(opcode, arch)
    pc0, s0 = pipe_class_of(opcode, "sm_120a"), arch_stall(opcode, "sm_120a")
    diffs, unverified = [], []
    if pc and pc0 and pc != pc0:
        diffs.append("pipe %s (sm_120a: %s)" % (pc, pc0))
    if s is not None and s0 is not None and s != s0:
        # A stall difference is a fact only when both stalls are measurements or an arch-specific rule; a
        # measured stall against an inferred one is reported as unverified.
        if (throughput_measured(opcode, arch) and throughput_measured(opcode, "sm_120a")) \
                or conv_fp64(opcode, "sm_120a") or is_alu64(opcode):
            diffs.append("stall %s (sm_120a: %s)" % (s, s0))
        else:
            unverified.append("stall %s (%s) vs sm_120a stall %s (%s)"
                              % (s, _rate_label(opcode, arch), s0, _rate_label(opcode, "sm_120a")))
    # Also the dependent-chain stall where it differs (B200's full-rate fp64: safe_stall 8 vs a
    # scoreboard on sm_120a), table against table: the contract exists on sm_120a only.
    ss, ss0 = _table_safe_stall(opcode, arch), _table_safe_stall(opcode, "sm_120a")
    if ss is not None and ss0 is not None:
        if ss != ss0 and ss != s:
            diffs.append("safe_stall %s (sm_120a: %s)" % (ss, ss0))
    else:
        b, b0 = _table_safe_stall_basis(opcode, arch), _table_safe_stall_basis(opcode, "sm_120a")
        if {b, b0} == {"scoreboard", "latency"}:
            diffs.append("safe_stall %s (sm_120a: %s)" % (b if ss is None else ss,
                                                          b0 if ss0 is None else ss0))
    tail = ("%s — cross-arch unverified (not both measured)" % "; ".join(unverified)
            if unverified else "")
    if diffs:
        return "DIFFERS from sm_120a — " + "; ".join(diffs) + ("; " + tail if tail else "")
    return tail or None


def describe(disasm: str, arch: str = "sm_120a") -> dict:
    """One-stop per-instruction summary for SASS editing (``kbox sass lookup``); a None field is unknown.

    The rate and latency numbers are the timing law's wherever it may be a default (NVIDIA's
    contract, a measured value, or one that does not lower kbox's); the *_basis fields name the
    kbox fallback otherwise, and an unmeasured law value kept off the default shows as *_inferred.
    ``throughput_stall_measured`` is True only when the shown interval's own source is a measurement.
    A warp MMA with fixed-latency results adds ``mma_result_cycles``. Any @guard is stripped first."""
    _require_known_arch(arch)
    q = strip_pred(disasm)
    pc = pipe_class_of(q, arch)
    port = _port_of(pc) if pc else None
    basis = safe_stall_basis(q, arch)
    sb = basis == "scoreboard"
    thr = arch_stall(q, arch)
    peak = op_peak(q, arch)
    # the stall field tops out at 15: a slower op's real issue interval stands beside it
    if throughput_basis(q, arch) == LAW_BASIS:
        interval = round(float(law_interval(q, arch)), 2)
    else:
        interval = round(4.0 / peak, 2) if peak else None
    peak_rec = _record(_RECORD_PEAK, q, arch) if pc else None
    lat_rec = None if sb else _record(_RECORD_LATENCY, q, arch)
    fresh = _record(_FRESH_ELAPSED, q, arch) if sb else None
    no_data = []
    if basis != "control":
        if pc is None:
            no_data.append("pipe_class")
        if thr is None:
            no_data.append("throughput_stall")
        if basis == "no-data":
            no_data.append("dependent_latency")
        if sb and fresh is None:
            no_data.append("min_elapsed_cycles")
    mma = _mma_result(q, arch)
    rec = ts.record(arch, _law_text(q))
    # the law answers first; a kbox table only where it says unknown or would lower kbox's
    tbasis = throughput_basis(q, arch)
    lpk = law_peak(q, arch) if tbasis == LAW_BASIS else None
    cad = None
    if lpk is not None:
        peak_rec = None  # the law's peak, not the record's
        cad = (law_row(q, arch) or {}).get("cadence") or {}
    rinfo = law_rate_info(q, arch)
    # a peak inferred from a one-warp cadence is not measured, though the cadence is CONFIRMED
    thr_measured = throughput_measured(q, arch)
    ldep = None if sb or not _law_dependent_applies(q, arch) else law_dependent_latency(q, arch)
    if ldep is not None:
        lat_rec = None
    dinfo = None if sb else law_dependent_info(q, arch)
    lrel = law_release(q, arch) if sb else None
    dep = None if sb else dependent_latency(q, arch)
    dep_basis = None if sb else dependent_latency_basis(q, arch)
    dep_obs = (ldep or {}).get("observed")
    if rec["status"] == "contract":  # NVIDIA's contract: the worst consumer's floor
        w = rec["worst"]
        dep, dep_basis = w["floor"], LAW_BASIS
        dep_obs = w["observed"] if w.get("observed") is not None and w["observed"] < w["floor"] else None
    out = {
        "opcode": disasm, "arch": arch, "pipe_class": pc, "issue_port": port,
        "law_units": (law_units(q, arch) or {}).get("value"),
        "peak_inst_per_cy": peak,
        "throughput_stall": thr,
        "throughput_basis": tbasis,
        "throughput_stall_measured": thr_measured,
        "throughput_status": law_interval_status(q, arch) if lpk is not None else None,
        "throughput_stall_capped": bool(interval is not None and _math.ceil(interval) > 15),
        "issue_interval_cy": interval,
        "law_cadence": ({"value": cad["value"], "unit": cad.get("unit")}
                        if cad and _law_known(cad) else None),
        # information only (STG on sm_120a: 8 from a peak inferred from a one-warp cadence)
        "law_throughput_stall_inferred": (rinfo or {}).get("throughput_stall"),
        "law_throughput_stall_inferred_status": (rinfo or {}).get("status"),
        # a variable-latency producer's dependents wait on a scoreboard, not a stall
        "dependent_latency_stall": dep,
        "dependent_latency_basis": dep_basis,
        # the law's silicon value below NVIDIA's contract: an observed lower bound, never a default
        "dependent_latency_observed": dep_obs,
        "law_dependent_latency_inferred": (dinfo or {}).get("value"),
        "law_dependent_latency_inferred_status": (dinfo or {}).get("status"),
        "dependent_latency_estimated": (False if sb or lat_rec is not None or ldep is not None
                                        or rec["status"] == "contract"
                                        else arch_latency_estimated(q, arch)),
        "release_cy": lrel["value"] if lrel else None,
        "safe_stall": safe_stall(q, arch),
        "safe_stall_source": safe_stall_source(q, arch),
        "safe_stall_basis": basis,
        "min_elapsed_cycles": fresh[0] if fresh else None,
        "no_data": no_data,
        "evidence": ([_law_evidence(arch, "peak", lpk)] if lpk else [])
                    + ([_law_evidence(arch, ldep["name"], ldep["field"])] if ldep else [])
                    + ([_law_evidence(arch, "release", lrel)] if lrel else [])
                    + [rec[1] for rec in (peak_rec, lat_rec, fresh, _pred64_guard(q, arch))
                       if rec is not None],
        "pipeline_split": pipeline_split(pc, arch) if pc else None,
        "operand_dependent": operand_dependent_note(q, arch),
        "cross_arch": cross_arch_note(q, arch),
        "control_no_pipe": control_no_pipe(q),
    }
    if rec["status"] == "fixed-over-15" and (rec["contract"] or mma is None):
        # NVIDIA's contract per row, with the silicon values under ``observed`` (lower bounds)
        out["mma_result_cycles"] = ts.mma_cycles(rec)
        out["evidence"].append(_mma_contract_evidence(rec))
    elif mma is not None:
        lo, hi, _width, acc = mma
        out["mma_result_cycles"] = {
            "rows_0_7": lo, "rows_8_15": hi, "accumulator": acc,
            # D -> the next MMA's C: interlocked for F32/S32, 23 cycles for F16 or untyped
            "chain": None if acc in ("F32", "S32") else _MMA_F16_CHAIN[arch],
            # D -> the next MMA's A/B (not interlocked); None: not measured for this type
            "to_mma_ab": _MMA_D_TO_AB[arch][acc]}
        out["evidence"].append(_MMA_EVIDENCE[arch])
    return out


def set_arch_stall(enc: bytes, opcode: str, arch: str = "sm_120a") -> bytes:
    """Splice the measured stall into ``enc``'s control word; unchanged when the pipe is unknown."""
    s = arch_stall(opcode, arch)
    return enc if s is None else _cubin.encode_control(enc, stall=s)


def _port_of(cls):
    if cls in ("fma_dual", "fma_heavy", "fma_packed", "fma_wide"):
        return "fma"
    if cls in ("alu_light", "alu_heavy"):
        return "alu"
    return cls


# SMSPs per SM on every arch kbox has tables for: the per-SM peaks are 4x a SMSP's rate
SMSPS_PER_SM = 4


def _timing_resolver():
    m = _ROW_MEMO.get()
    if m is not None and "_resolver" in m:
        return m["_resolver"]
    mod = _timing_resolver_uncached()
    if m is not None:
        m["_resolver"] = mod
    return mod


def _timing_resolver_uncached():
    root = _sass_isa_root()
    if root is None:
        return None
    path = os.path.join(root, "timing", "resolve.py")
    cache = _session.current().timing_resolvers
    mod = cache.get(path)
    if mod is None:
        if not os.path.exists(path):
            return None
        import importlib.util
        spec = importlib.util.spec_from_file_location("kbox_sass_isa_timing_resolve", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cache[path] = mod
    return mod


def issue_law(arch: str) -> Optional[dict]:
    """The law's issue model for ``arch`` ({per_cycle, dual_issue, record}), or None without an entry. A
    law present but unreadable raises TimingLawError, never a silent "no law"."""
    try:
        res = _timing_resolver()
    except Exception as e:  # resolve.py present but does not load
        raise TimingLawError("sass-isa timing/resolve.py does not load: %s: %s"
                             % (type(e).__name__, e)) from e
    if res is None:
        return None
    try:
        ent = res.entry(arch)
    except Exception as e:
        raise TimingLawError("the timing law for %s cannot be read: %s: %s"
                             % (arch, type(e).__name__, e)) from e
    if not ent or "issue" not in ent:
        return None  # the law has no issue model for the arch
    issue = ent.get("issue")
    pc_ = issue.get("per_cycle") if isinstance(issue, dict) else None
    if not isinstance(pc_, (int, float)) or isinstance(pc_, bool) or not pc_ > 0 \
            or not _math.isfinite(pc_) or not isinstance(issue.get("dual_issue", False), bool):
        raise TimingLawError("the timing law's issue model for %s is not a rate: %r" % (arch, issue))
    src = ((issue.get("_prov") or {}).get("source") or {})
    return {"per_cycle": issue["per_cycle"], "dual_issue": bool(issue.get("dual_issue")),
            "record": "sass-isa/timing/law.json %s issue (%s)" % (arch, src.get("record") or "?")}


# The timing law (sass-isa timing/law.json via resolve.py) is the one authority for per-instruction
# rates and latencies, the numbers KernelScope shows too. kbox's own tables answer only where the
# law says unknown, and say so (TABLE_BASIS / CLASS_BASIS). Pipe identity stays the catalog's.
# safe_stall never drops below the law's values or NVIDIA's contract for them.
LAW_BASIS = "timing law"
# a kbox measured table or a sealed record, where the law says unknown
TABLE_BASIS = "kbox table fallback"
# kbox's pipe-class rate, where the law and the tables have nothing
CLASS_BASIS = "kbox pipe-class fallback"
# kernel_cost's name for its fallback rows
COST_FALLBACK_BASIS = "kbox cost-model fallback"
# appended to a cost row's basis when the read-port model halved its rate (fma_dual, no reuse)
READ_PORT_HALVED = " x 1/2 (kbox read-port model)"
# a law status that is a measurement on the arch (resolve.MEASURED)
_LAW_MEASURED = frozenset({"CONFIRMED", "measured"})


def _law_text_roots(res, arch: str) -> frozenset:
    """Roots whose text settles their timing in ``arch``'s law entry (bubbles, S2R's register, ...):
    their row text goes to the resolver, as KernelScope's pipemodel does; every other row resolves by
    mnemonic."""
    E = res.entry(arch) or {}
    units = E.get("units") or {}
    out = {"S2R"}
    for r in (E.get("pipe_map") or {}).get("rules") or ():
        if r.get("bubble"):
            out |= {f.split(".")[0].rstrip("*") for f in r.get("forms") or ()}
    out |= {f.split(".")[0] for f in (((units.get("xu") or {}).get("ur_source") or {}).get("forms")
                                      or ())}
    out |= {f.split(".")[0] for f in (((units.get("fp64") or {}).get("bubble_release") or {})
                                      .get("forms") or ())}
    out |= {k.split(".")[0] for k, v in ((E.get("fixed_overrides") or {}).get("values") or {}).items()
            if isinstance(v, dict) and v.get("dest")}
    for u in units.values():
        g = u.get("guard_off") if isinstance(u, dict) else None
        if isinstance(g, dict):
            out |= {f.split(".")[0] for f in (g.get("value") or {})}
    return frozenset(out)


class TimingLawError(ValueError):
    """The timing law exists but cannot be read or answered: kbox refuses rather than show a table
    fallback as if the law had said unknown."""


# seconds a law_row input stamp is reused before the files are looked at again
_LAW_STAMP_TTL_S = 1.0


def _law_ctx(arch: str):
    """(resolver, memo, stamp) for ``arch``, or None without a law for it. ``stamp`` names every file
    resolve() reads for the arch, refreshed at most every _LAW_STAMP_TTL_S."""
    try:
        res = _timing_resolver()
    except Exception as e:  # resolve.py present but does not load
        raise TimingLawError("sass-isa timing/resolve.py does not load: %s: %s"
                             % (type(e).__name__, e)) from e
    if res is None:
        return None
    import time
    memo = _session.current().law_rows
    sk = (res.__file__, arch, "_stamp")
    now = time.monotonic()
    hit = memo.get(sk)
    if hit is None or now - hit[0] > _LAW_STAMP_TTL_S:
        try:
            ent = res.entry(arch)
            cat = os.path.join(os.path.dirname(os.path.dirname(res.__file__)), "schemas", arch,
                               "pipes.json")
            try:
                st = os.stat(cat)
                cat_id = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)
            except OSError:
                cat_id = None
            stamp = (res.law_digest(), cat_id, res.identical_inputs(arch)) if ent else None
        except Exception as e:
            raise TimingLawError("the timing law for %s cannot be read: %s: %s"
                                 % (arch, type(e).__name__, e)) from e
        if hit is not None and hit[1] != stamp:
            # the inputs changed: drop the arch's rows memoized under the old stamp
            old = hit[1]
            for k in [k for k in memo if len(k) > 2 and k[0] == res.__file__ and k[1] == old
                      and k[2] == arch]:
                del memo[k]
        hit = memo[sk] = (now, stamp)
    return (res, memo, hit[1]) if hit[1] is not None else None


def law_row(opcode: str, arch: str) -> Optional[dict]:
    """The timing law's field objects for one instruction (``resolve.resolve``), or None without a law
    for ``arch``; a law that fails to answer raises TimingLawError. Memoized per law and catalog
    identity."""
    ctx = _law_ctx(arch)
    if ctx is None:
        return None
    res, memo, stamp = ctx
    q = strip_pred(opcode or "").replace(";", " ").strip()
    mn = _mnemonic_of(q)
    if not mn:
        return None
    try:
        tk = (res.__file__, stamp, arch, "_text_roots")
        roots = memo.get(tk)
        if roots is None:
            roots = memo[tk] = _law_text_roots(res, arch)
        text = q if (mn.split(".")[0] in roots and " " in q) else None
        key = (res.__file__, stamp, arch, mn, text)
        r = memo.get(key)
        if r is None:
            r = memo[key] = res.resolve(arch, mn, text)
        return r
    except Exception as e:
        raise TimingLawError("the timing law cannot resolve %s on %s: %s: %s"
                             % (mn, arch, type(e).__name__, e)) from e


def _law_call(arch: str, opcode: str, what: str) -> dict:
    ctx = _law_ctx(arch)
    mn = _mnemonic_of(opcode)
    if ctx is None or not mn:
        return {}
    res, memo, stamp = ctx
    key = (res.__file__, stamp, arch, mn, "_" + what)
    u = memo.get(key)
    if u is None:
        try:
            u = memo[key] = getattr(res, what)(arch, mn) or {}
        except Exception as e:
            raise TimingLawError("the timing law's %s cannot answer %s on %s: %s: %s"
                                 % (what, mn, arch, type(e).__name__, e)) from e
    return u


def law_upred(opcode: str, arch: str) -> dict:
    """The law's uniform-predicate result reads of a UP writer (UISETP, VOTEU, ...); {} otherwise."""
    res = _timing_resolver()
    mn = _mnemonic_of(opcode)
    if res is None or not mn or mn.split(".")[0] not in getattr(res, "UPRED_ROOTS", ()):
        return {}
    return _law_call(arch, opcode, "upred_result")


def _law_known(f) -> bool:
    """A law field holding a number; a known field without a number is a broken law (TimingLawError)."""
    if not isinstance(f, dict) or f.get("status") in (None, "unknown"):
        return False
    v = f.get("value")
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not _math.isfinite(v):
        raise TimingLawError("the timing law gives a %s field no number: %r"
                             % (f.get("status"), {k: f.get(k) for k in ("value", "unit", "status")}))
    return True


def _law_evidence(arch: str, name: str, f: dict) -> str:
    src = f.get("source") or {}
    return "timing law %s %s = %s %s (%s)" % (arch, name, f["value"], f.get("unit") or "",
                                             src.get("record") or f.get("status"))


def law_peak(opcode: str, arch: str) -> Optional[dict]:
    """The law's peak rate field (inst/SM/cy) for ``opcode`` on ``arch``, or None."""
    r = law_row(opcode, arch)
    f = (r or {}).get("peak")
    if not _law_known(f):
        return None
    if f["value"] <= 0:
        raise TimingLawError("the timing law's %s peak for %s on %s is not a rate: %r"
                             % (f.get("status"), opcode, arch, f["value"]))
    return f


def law_interval(opcode: str, arch: str) -> Optional[float]:
    """The law's issue interval (cy/op/SMSP with all four SMSPs issuing: 4 / peak). A peak derived from
    a cadence uses that exact cadence, so a rounded peak never moves a stall (65 cy, not 65.04)."""
    src = _law_interval_source(opcode, arch)
    return src[0] if src else None


def law_interval_status(opcode: str, arch: str) -> Optional[str]:
    """The law status of the number law_interval shows: its cadence's when the interval is that cadence,
    else its peak's (a peak inferred from one warp's cadence stays inferred)."""
    src = _law_interval_source(opcode, arch)
    return src[1].get("status") if src else None


def _law_interval_source(opcode: str, arch: str) -> Optional[tuple]:
    lp = law_peak(opcode, arch)
    if lp is None:
        return None
    cad = (law_row(opcode, arch) or {}).get("cadence") or {}
    if lp.get("from") == ["cadence"] and _law_known(cad) and cad["value"] > 0 \
            and cad.get("unit") in ("cy/op/SMSP", "cy/op/SM"):
        return float(cad["value"] * (4 if cad["unit"] == "cy/op/SM" else 1)), cad
    return 4.0 / lp["value"], lp


def throughput_measured(opcode: str, arch: str = "sm_120a") -> bool:
    """Whether arch_stall's number for ``opcode`` is a direct measurement on ``arch``; False is a derived
    rate."""
    if throughput_basis(opcode, arch) == LAW_BASIS:
        return law_interval_status(opcode, arch) in _LAW_MEASURED
    return stall_measured(opcode, arch)


def law_dependent_latency(opcode: str, arch: str) -> Optional[dict]:
    """{value, status, name, field}: the law's dependent latency of a fixed-latency result (raw_same,
    or the later of a predicate's data and guard reads), or None when the law has no such number."""
    r = law_row(opcode, arch)
    if not r or not r.get("fixed"):
        return None
    if _law_known(r.get("raw_same")):
        return _with_contract("raw_same", r["raw_same"])
    preds = [(n, r[n]) for n in ("pred_guard", "pred_data") if _law_known(r.get(n))]
    up = law_upred(opcode, arch)
    preds += [("upredicate." + n, up[n]) for n in ("guard", "data") if _law_known(up.get(n))]
    if preds:
        return max((_with_contract(n, f) for n, f in preds), key=lambda d: d["value"])
    return None


def _with_contract(name: str, f: dict) -> dict:
    """A law field as a default may use it: NVIDIA's contract where the silicon value is below it, the
    silicon value then kept as ``observed`` (a lower bound, never the default)."""
    c = f.get("contract")
    if isinstance(c, int) and not isinstance(c, bool) and c > f["value"]:
        return {"value": c, "status": "contract", "name": name, "field": f, "observed": f["value"]}
    return {"value": f["value"], "status": f.get("status"), "name": name, "field": f, "observed": None}


def law_release(opcode: str, arch: str) -> Optional[dict]:
    """The law's write release of a variable-latency row (cycles until its scoreboard clears), or None."""
    r = law_row(opcode, arch)
    f = (r or {}).get("release")
    return f if r and not r.get("fixed") and _law_known(f) else None


def law_units(opcode: str, arch: str) -> Optional[dict]:
    """``{value: [units], status}``: the lanes KernelScope's PIPELINE view draws the row on, or None."""
    r = law_row(opcode, arch)
    f = (r or {}).get("units")
    if isinstance(f, dict) and f.get("value") and f.get("status") not in (None, "unknown"):
        return {"value": list(f["value"]), "status": f.get("status")}
    return None


# imported last: import cycles are harmless
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit.operands import (  # noqa: E402,F401
    dest_and_reads, dest_pair_width, reads_pair_expanded, strip_pred, ur_dest_and_reads, ur_dest_width,
    ur_overwrite_regs, ur_reads_expanded)
from kerneltools.sassedit.hazards import (  # noqa: E402,F401
    _fma_has_reuse, control_advisories, find_hazards, half_latency, reuse_regression)
from kerneltools.sassedit.cost import (  # noqa: E402,F401
    annotate_sass, chain_latency, critical_path, critical_path_cycles, decode_kernel, disasm_by_idx,
    issued_rows, kernel_cost, sass_analysis)

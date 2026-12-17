"""Latency class tables, SASS opcode classification, and calibration provenance
for the SM Latency Model in ``pipemodel.analyze`` (docs/PIPELINE_VIEW.md)."""
from __future__ import annotations

import collections
import json
import os
import re
import statistics

from . import sasstext
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from .latency_path import (MAX_PATH_INSNS, NO_BARRIER, NUM_BARRIERS, _CALL_BASES,  # noqa: F401
    _EXIT_ROOTS, _walk_counts, Ctrl, DepDistance, ExecutedPath, dependency_distances,
    executed_path, read_ctrl)


@dataclass(frozen=True)
class LatencyClass:
    """One symbolic latency class: ``completion`` (cycles from issue until the result is
    available or the write barrier clears), ``read_release`` (until sources are consumed or
    the read barrier clears; defaults to ``completion``) and the required ``provenance``
    ("estimate:<source>", "measured:<method>", "symbolic"). ``load_width_cost``
    adds the measured L1 LDG width excess to a 32-bit completion baseline."""
    name: str
    completion: int
    read_release: Optional[int] = None
    provenance: str = "symbolic"
    load_width_cost: bool = False

    @property
    def release(self) -> int:
        return self.completion if self.read_release is None else self.read_release


def _classes(rows, arch):
    result = {}
    for name, (cycles, release, width, tier) in rows.items():
        tag = f"seed:sass_isa {arch} silicon" if tier == "observed" else tier + ":"
        result[name] = LatencyClass(name, cycles, release, tag, width)
    return result


def default_class_table() -> Dict[str, LatencyClass]:
    return _classes({'alu': [4, None, False, 'observed'], 'fma': [4, None, False, 'observed'], 'fp16': [4, None, False, 'estimate'], 'fp64': [64, None, False, 'observed'], 'control': [5, None, False, 'estimate'], 'memory_global': [350, 25, False, 'observed'], 'memory_shared': [28, 15, False, 'observed'], 'memory_const_ldc': [60, 15, False, 'estimate'], 'memory_local': [350, 25, False, 'estimate'], 'store': [20, 20, False, 'estimate'], 'atomic': [114, 25, False, 'observed'], 'sfu': [18, None, False, 'observed'], 's2r': [15, None, False, 'estimate'], 'warp_comm': [42, None, False, 'observed'], 'tex': [400, 25, False, 'estimate'], 'barrier_sync': [30, None, False, 'estimate'], 'tensor': [29, 17, False, 'observed'], 'async_copy': [116, 25, False, 'observed'], 'unknown': [16, None, False, 'estimate'], 'mbarrier': [16, None, False, 'unmeasured'], 'warpgroup_sync': [16, None, False, 'unmeasured'], 'fence': [16, None, False, 'unmeasured'], 'tensor_memory': [16, None, False, 'unmeasured']}, "sm_120")


UNMEASURED_PREFIX = "unmeasured:"

_UNMEASURED_PLACEHOLDER = 16

_PLACEHOLDER_NOTE = ("; the replay uses the symbolic %d-cycle placeholder of "
                     "class unknown: not a measurement, not NVIDIA's contract"
                     % _UNMEASURED_PLACEHOLDER)

# known op families with no measured latency (G8, tma_ring) -> why; a Stage-1 calibration
# entry replaces the placeholder
UNMEASURED_CLASSES: Dict[str, str] = {
    "mbarrier": ("SYNCS / USYNCS / ARRIVES / UTCBAR (mbarrier init, arrive, "
                 "expect-tx, try_wait / test_wait, tcgen05.commit): the pipe "
                 "is the catalog's (pipe_adu, NCU-measured on sm_103a); no "
                 "arrive or phase-check latency is measured on any arch, and "
                 "a try_wait's cost is the producer's, a multi-warp quantity"
                 + _PLACEHOLDER_NOTE),
    "warpgroup_sync": ("WARPGROUP.ARRIVE / WARPGROUP.DEPBAR (wgmma.fence, "
                       "wgmma.commit/wait_group, sm_90a): a wait on the "
                       "warpgroup's in-flight wgmma; no latency is measured "
                       "and the catalog's pipe (pipe_adu) has no evidence"
                       + _PLACEHOLDER_NOTE),
    "fence": ("FENCE.VIEW.ASYNC.* (fence.proxy.async) and the other FENCE "
              "forms: the pipe is the catalog's (pipe_lsu, NCU-measured on "
              "sm_103a); no fence latency is measured on any arch"
              + _PLACEHOLDER_NOTE),
    "tensor_memory": ("tcgen05 tensor-memory ops: LDTM / LDT (tcgen05.ld), "
                      "STTM / STT (tcgen05.st), UTCCP (tcgen05.cp), UTCSHIFT "
                      "(tcgen05.shift), UTCATOMSWS (tcgen05.alloc / dealloc); "
                      "on-SM tensor memory, not shared memory: no LDTM / STTM "
                      "latency is measured on any arch"
                      + _PLACEHOLDER_NOTE),
}


def is_unmeasured(cls: Optional["LatencyClass"]) -> bool:
    """True for a placeholder class: it may replay, flagged, but is never shown as a latency."""
    return bool(cls is not None and str(cls.provenance or "").startswith(UNMEASURED_PREFIX))


# fixed-latency pipe classes: the pipeline view draws them through their fixed lane where no
# timing law names the form
FIXED_CLASSES = frozenset({"alu", "fma", "fp16"})


# calibration tables (measured/tools/calibrate_latency.py): <repo>/work/calibration/<arch>.json
_CAL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "work", "calibration")


def arch_spellings(arch: Optional[str]) -> List[str]:
    """``arch``, then its other spellings (sm_120 and sm_120a are one GPU): silicon results
    and Stage-1 files are filed under ``sm_120`` while the pipeline asks for ``sm_120a``."""
    if not arch:
        return []
    from rsi_core.arches import ARCH_ALIAS, canonical_arch
    canon = canonical_arch(arch, alias=True)
    out = [arch]
    if canon:
        out += [canon] + sorted(a for a, c in ARCH_ALIAS.items() if c == canon)
    return list(dict.fromkeys(out))


def calibration_path(arch: str, cal_dir: Optional[str] = None) -> str:
    """The first spelling of ``arch`` with a Stage-1 file under ``cal_dir``, else the
    requested spelling's path."""
    d = cal_dir or _CAL_DIR
    for a in arch_spellings(arch):
        p = os.path.join(d, "%s.json" % a)
        if os.path.exists(p):
            return p
    return os.path.join(d, "%s.json" % (arch or ""))


# path -> (stat key, bytes) of the measured-latency JSON files read on every build (the calibration
# and the silicon seed's results). A rewrite always moves st_ctime_ns, so a changed file is re-read and
# an unchanged one only re-stat'ed. That also lets a child forked after the first read skip the read:
# the ephemeral session zygote reads them once (serve/buildmemo.py:static_material) for every op.
_JSON_BYTES: Dict[str, Tuple[tuple, bytes]] = {}


def _json_at(path: str):
    """``json.load`` of ``path``, reading its bytes again only when its stat moved. It raises as
    ``open`` and ``json.loads`` would: OSError for a missing file, ValueError for malformed JSON."""
    from .statkey import from_stat
    key = from_stat(os.stat(path))
    hit = _JSON_BYTES.get(path)
    if hit is None or hit[0] != key:
        with open(path, "rb") as f:
            hit = (key, f.read())
        _JSON_BYTES[path] = hit
    return json.loads(hit[1])


def load_calibration(path: str,
                     notes: Optional[List[str]] = None,
                     base: Optional[Dict[str, LatencyClass]] = None
                     ) -> Dict[str, LatencyClass]:
    """Merge measured classes over base seeds, keeping provenance. Entries need completion;
    unknown names raise or add rejection notes. A literal Stage-1 seed echo never overwrites
    a silicon-derived base value."""
    data = _json_at(path)
    literal = default_class_table()
    table = dict(base) if base is not None else default_class_table()
    classes = data.get("classes")
    if not isinstance(classes, Mapping):
        raise ValueError("calibration %s: no 'classes' object" % path)
    for name, c in classes.items():
        if not isinstance(c, Mapping) or "completion" not in c:
            raise ValueError("calibration %s: entry %r missing completion" % (path, name))
        if name not in table:
            msg = ("calibration %s: unknown class %r rejected (not a model "
                   "class — typo? its measurement is NOT applied; the seed "
                   "table entry it may have meant is unchanged)" % (path, name))
            if notes is None:
                raise ValueError(msg)
            notes.append(msg)
            continue
        rr = c.get("read_release")
        entry = LatencyClass(
            name=name, completion=int(c["completion"]),
            read_release=(int(rr) if rr is not None else None),
            provenance=str(c.get("provenance") or "loaded:unlabeled"),
            load_width_cost=bool(c.get("load_width_cost", False)))
        # a seed echo carries no measurement: never let it clobber a silicon-derived base
        if (base is not None and entry == literal.get(name) and table[name] != entry):
            continue
        table[name] = entry
    return table


def calibrated_class_table(arch: str = "sm_120",
                           cal_dir: Optional[str] = None,
                           notes: Optional[List[str]] = None,
                           solver_root_dir: Optional[str] = None
                           ) -> Dict[str, LatencyClass]:
    """Silicon-derived seeds, else the arch's own labelled seed, else the literals; then the
    arch's Stage-1 calibration on top. Every class keeps its provenance."""
    base = load_silicon_seed(solver_root_dir, arch=arch, notes=notes) \
        if arch else None
    if base is None and arch:
        base = arch_seed_table(arch)
    path = calibration_path(arch, cal_dir)
    if arch and os.path.exists(path):
        return load_calibration(path, notes=notes, base=base)
    return base if base is not None else default_class_table()








DC_GAP = "no class value"
_DC_LAW = {'sm_100a': {'alu': ['IADD3', 'raw_same', 4], 'fma': ['FFMA', 'raw_same', 4], 'fp16': ['HFMA2', 'raw_same', 4], 'fp64': ['DFMA', 'raw_same', 8], 'sfu': ['MUFU.RCP', 'release', 17], 'memory_shared': ['LDS', 'release', 23], 'memory_const_ldc': ['LDC', 'release', 25], 's2r': ['S2R', 'release', 23], 'warp_comm': ['SHFL.IDX', 'release', 26], 'tensor': ['HMMA.16816.F32', 'raw_d0', 15]}, 'sm_103a': {'alu': ['IADD3', 'raw_same', 4], 'fma': ['FFMA', 'raw_same', 4], 'fp16': ['HFMA2', 'raw_same', 4], 'fp64': ['DADD', 'release', 48], 'sfu': ['MUFU.RCP', 'release', 18], 'memory_shared': ['LDS', 'release', 23], 'memory_const_ldc': ['LDC', 'release', 25], 's2r': ['S2R', 'release', 23], 'warp_comm': ['SHFL.IDX', 'release', 26], 'tensor': ['HMMA.16816.F32', 'raw_d0', 14]}}
_DC_RECORDS = {'memory_global': [313, 25], 'atomic': [350, 25], 'control': [8, None]}
_DC_ESTIMATES = ['memory_local', 'store', 'tex', 'barrier_sync', 'async_copy', 'unknown']


def datacenter_arch(arch: Optional[str]) -> Optional[str]:
    """The canonical spelling of ``arch`` for a Blackwell datacenter part with a B200 / B300
    seed, else None."""
    if not arch:
        return None
    from rsi_core.arches import LOCALITY_ARCHES, canonical_arch
    canon = canonical_arch(arch, alias=True)
    return canon if canon in LOCALITY_ARCHES and canon in _DC_LAW else None


def _law_value(arch: str, form: str, fld: str) -> Tuple[Optional[int], str]:
    """(value, status) of one resolve() field from the timing law, or (None, why not)."""
    try:
        from .pipemodel import timing
        f = (timing().resolve(arch, form) or {}).get(fld) or {}
    except Exception as e:                  # no checkout, no law, a bad law
        return None, "timing law unavailable: %s: %s" % (type(e).__name__, e)
    v = f.get("value")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None, "the timing law gives %s.%s no value on %s (%s)" % (
            form, fld, arch, f.get("status") or "unknown")
    return int(round(v)), str(f.get("status") or "unknown")


def datacenter_seed_table(arch: Optional[str]) -> Optional[Dict[str, LatencyClass]]:
    """The B200 / B300 class seed for a datacenter arch, or None. Every class is labelled:
    ``seed:sass_isa <arch> silicon (...)``, ``estimate: no B200/B300 measurement (gap G14)``,
    or (G8 families) ``unmeasured:``."""
    canon = datacenter_arch(arch)
    if canon is None:
        return None
    base = default_class_table()
    out: Dict[str, LatencyClass] = {}
    for name, (form, fld, fallback) in _DC_LAW[canon].items():
        value, _ = _law_value(canon, form, fld)
        out[name] = LatencyClass(name, value if value is not None else fallback,
                                 provenance=f"seed:sass_isa {canon} silicon")
    for name, (value, release) in _DC_RECORDS.items():
        if canon != "sm_103a" and value < base[name].completion:
            old = base[name]
            out[name] = LatencyClass(name, old.completion, old.read_release, "estimate:")
        else:
            out[name] = LatencyClass(name, value, release, "seed:sass_isa sm_103a silicon")
    for name in _DC_ESTIMATES:
        old = base[name]
        out[name] = LatencyClass(name, old.completion, old.read_release, "estimate:")
    for name in UNMEASURED_CLASSES:
        c = base[name]
        out[name] = LatencyClass(name, c.completion, c.read_release,
                                 "%s; %s" % (c.provenance, DC_GAP))
    missing = set(base) - set(out)
    if missing:                           # a new class must be decided here too
        raise AssertionError("datacenter seed: no decision for class(es) %s"
                             % ", ".join(sorted(missing)))
    return out






PB_GAP = {'sm_89': {'alu': [4, None, False, 'observed'], 'fma': [4, None, False, 'observed'], 'fp16': [5, None, False, 'observed'], 'memory_shared': [24, 15, False, 'measured'], 'fp64': [64, None, False, 'estimate'], 'control': [5, None, False, 'estimate'], 'memory_global': [350, 25, False, 'estimate'], 'memory_const_ldc': [60, 15, False, 'estimate'], 'memory_local': [350, 25, False, 'estimate'], 'store': [20, 20, False, 'estimate'], 'atomic': [114, 25, False, 'estimate'], 'sfu': [18, None, False, 'estimate'], 's2r': [15, None, False, 'estimate'], 'warp_comm': [42, None, False, 'estimate'], 'tex': [400, 25, False, 'estimate'], 'barrier_sync': [30, None, False, 'estimate'], 'tensor': [29, 17, False, 'estimate'], 'async_copy': [116, 25, False, 'estimate'], 'unknown': [16, None, False, 'estimate'], 'mbarrier': [16, None, False, 'unmeasured'], 'warpgroup_sync': [16, None, False, 'unmeasured'], 'fence': [16, None, False, 'unmeasured'], 'tensor_memory': [16, None, False, 'unmeasured']}, 'sm_90a': {'alu': [4, None, False, 'observed'], 'fma': [4, None, False, 'observed'], 'fp16': [5, None, False, 'observed'], 'fp64': [8, None, False, 'estimate'], 'control': [5, None, False, 'estimate'], 'memory_global': [350, 25, False, 'estimate'], 'memory_shared': [28, 15, False, 'estimate'], 'memory_const_ldc': [60, 15, False, 'estimate'], 'memory_local': [350, 25, False, 'estimate'], 'store': [20, 20, False, 'estimate'], 'atomic': [114, 25, False, 'estimate'], 'sfu': [18, None, False, 'estimate'], 's2r': [15, None, False, 'estimate'], 'warp_comm': [42, None, False, 'estimate'], 'tex': [400, 25, False, 'estimate'], 'barrier_sync': [30, None, False, 'estimate'], 'tensor': [29, 17, False, 'estimate'], 'async_copy': [116, 25, False, 'estimate'], 'unknown': [16, None, False, 'estimate'], 'mbarrier': [16, None, False, 'unmeasured'], 'warpgroup_sync': [16, None, False, 'unmeasured'], 'fence': [16, None, False, 'unmeasured'], 'tensor_memory': [16, None, False, 'unmeasured']}}


def preblackwell_arch(arch: Optional[str]) -> Optional[str]:
    """The canonical spelling of ``arch`` for sm_89 (L4) or sm_90a (H100), else None."""
    if not arch:
        return None
    from rsi_core.arches import canonical_arch
    canon = canonical_arch(arch, alias=True)
    return canon if canon in PB_GAP else None


def preblackwell_seed_table(arch: Optional[str]) -> Optional[Dict[str, LatencyClass]]:
    """The Ada / Hopper class seed, or None: the arch's own numbers with their records,
    labelled estimates for the rest, ``unmeasured:`` for the G8 families."""
    canon = preblackwell_arch(arch)
    if canon is None:
        return None
    return _classes(PB_GAP[canon], canon)


def arch_seed_table(arch: Optional[str]) -> Optional[Dict[str, LatencyClass]]:
    """The own-arch seed of an arch with no silicon results dir (B200 / B300, L4 / H100),
    else None."""
    return datacenter_seed_table(arch) or preblackwell_seed_table(arch)






# classes whose completion may come from the per-opcode latency files via classify()
_SIL_INSTR_CLASSES = ("alu", "fma", "fp16", "fp64", "sfu")


def silicon_results_dir(solver_root_dir: Optional[str] = None, arch: str = "sm_120") -> str:
    """Directory of the final class and opcode latency tables."""
    from .sasspatch import solver_root
    names = arch_spellings(arch) or [arch]
    env = os.environ.get("SILICON_LATENCY_RESULTS")
    if env:
        for a in names:
            if os.path.isdir(os.path.join(env, a)):
                return os.path.join(env, a)
        return os.path.join(env, arch)
    # rsi_core raises Unresolved when no checkout proves itself; a refused override is never
    # read (CORE-Q2)
    root = solver_root(solver_root_dir)
    base = os.path.join(root, "timing", "latency")
    for a in names:                     # the results are filed as sm_120
        if os.path.isdir(os.path.join(base, a)):
            return os.path.join(base, a)
    return os.path.join(base, arch)


def silicon_available(solver_root_dir: Optional[str] = None,
                      arch: str = "sm_120") -> Tuple[bool, str]:
    """(ok, results-dir-or-reason): a missing checkout or arch is a normal state."""
    try:
        d = silicon_results_dir(solver_root_dir, arch)
    except FileNotFoundError as e:    # rsi_core Unresolved: no checkout
        return False, "no sass-isa checkout: %s" % e
    if not os.path.isdir(d):
        return False, "no sass_isa silicon results dir: %s" % d
    return True, d


def load_silicon_seed(solver_root_dir: Optional[str] = None,
                      arch: str = "sm_120",
                      notes: Optional[List[str]] = None
                      ) -> Optional[Dict[str, LatencyClass]]:
    """Load the final per-class latencies where available."""
    ok, where = silicon_available(solver_root_dir, arch)
    if not ok:
        return None
    return _classes(_json_at(os.path.join(where, "latency.json"))["classes"], arch)


# catalog compute pipe -> latency class; other pipes take _BEHAVIOUR_CLASS
_PIPE_CLASS: Dict[str, str] = {
    "pipe_alu": "alu", "pipe_uniform": "alu",
    "pipe_fma": "fma", "pipe_fmaheavy": "fma",
    "pipe_fp64": "fp64",
    "pipe_xu": "sfu",
    "pipe_tensor": "tensor",
    "pipe_tex": "tex",          # the texture / surface unit (scoreboarded)
}

# behaviour classes: how an op completes, whatever pipe the catalog names (VOTE runs on
# pipe_alu but completes like a warp exchange; R2UR is a barrier setter)
_BEHAVIOUR_CLASS: Dict[str, str] = {
    # warp communication (scoreboard-protected); CREDUX is REDUX's twin
    "VOTE": "warp_comm", "VOTEU": "warp_comm", "SHFL": "warp_comm",
    "REDUX": "warp_comm", "CREDUX": "warp_comm", "MATCH": "warp_comm",   # match.sync
    # special-register and cross-datapath reads (scoreboard-protected); B2R reads a barrier's state
    "S2R": "s2r", "S2UR": "s2r", "R2UR": "s2r", "B2R": "s2r",
    # memory, by space
    "LDG": "memory_global", "LD": "memory_global", "LDL": "memory_local",
    "LDS": "memory_shared", "LDSM": "memory_shared", "LDC": "memory_const_ldc",
    "ULDC": "memory_const_ldc",
    "LDCU": "memory_const_ldc",   # Blackwell's const -> uniform-register load (ULDC's successor)
    "STG": "store", "ST": "store", "STL": "store", "STS": "store",
    "STAS": "store",              # st.async: a store to a cluster peer's shared memory
    "CCTL": "store", "CCTLL": "store",
    "ATOM": "atomic", "ATOMG": "atomic", "ATOMS": "atomic", "RED": "atomic",
    "REDG": "atomic",             # red.global, RED's global form as ATOMG is ATOM's
    "LDGSTS": "async_copy", "CPASYNC": "async_copy",
    # TMA / bulk / tensor-memory movers sit on pipe_tensor but move data asynchronously
    "UBLKCP": "async_copy", "UBLKPF": "async_copy", "UBLKRED": "async_copy",
    "UTMALDG": "async_copy", "UTMASTG": "async_copy", "UTMAREDG": "async_copy",
    "UTMAPF": "async_copy", "UTMACCTL": "async_copy",
    "UTMACMDFLUSH": "async_copy",
    # tcgen05 tensor memory (G8): its own class, unmeasured
    "LDTM": "tensor_memory", "LDT": "tensor_memory",
    "STTM": "tensor_memory", "STT": "tensor_memory",
    "UTCCP": "tensor_memory", "UTCSHIFT": "tensor_memory",
    "UTCATOMSWS": "tensor_memory",
    # mbarrier ops (G8); UTCBAR is tcgen05.commit, ARRIVES cp.async.mbarrier.arrive
    "SYNCS": "mbarrier", "USYNCS": "mbarrier", "ARRIVES": "mbarrier",
    "UTCBAR": "mbarrier",
    # warpgroup sync with the wgmma side (sm_90a): wgmma.fence / wait_group
    "WARPGROUP": "warpgroup_sync",
    # proxy / memory fences (fence.proxy.async is FENCE.VIEW.ASYNC)
    "FENCE": "fence",
    # synchronization / control flow; UCGABAR_ARV / _WAIT are barrier.cluster.arrive / .wait
    "BAR": "barrier_sync", "UCGABAR_ARV": "barrier_sync", "UCGABAR_WAIT": "barrier_sync",
    "MEMBAR": "control", "ERRBAR": "control", "CGAERRBAR": "control",
    # LDGDEPBAR is cp.async.commit_group, USETMAXREG setmaxnreg, ENDCOLLECTIVE the end of a
    # warp-collective region: none writes a register, so the stall count decides their issue
    "DEPBAR": "control", "LDGDEPBAR": "control", "USETMAXREG": "control",
    "ENDCOLLECTIVE": "control", "BSYNC": "control",
    "BSSY": "control", "BREAK": "control", "BMOV": "control",
    "BRA": "control", "BRX": "control", "BRXU": "control", "JMP": "control",
    "JMX": "control", "CALL": "control", "RET": "control", "EXIT": "control",
    "YIELD": "control", "NANOSLEEP": "control", "WARPSYNC": "control",
    "KILL": "control", "RPCMOV": "control", "ACQBULK": "control",
    "BPT": "control",           # BPT.TRAP: a trap (pipe_cbu), control flow
}

# roots the catalog puts on a compute pipe that are not compute ops: "unknown", flagged
_UNCLASSIFIED: Dict[str, str] = {
    "ALD": "attribute load (graphics): pipe_alu in the catalog, but a memory "
           "read with no measured latency",
    "IPA": "attribute interpolation (graphics): pipe_alu in the catalog, no "
           "behaviour class fits",
    "USETSHMSZ": "sets the shared-memory size (a configuration op): "
                 "pipe_alu in the catalog, not arithmetic",
    "QSPC": "isspacep, an address-space query: pipe_lsu in the catalog, its "
            "result scoreboarded, and no latency measured",
}

# compute roots with no catalog pipe on some arch keep their old class -> (class, why)
_NO_CATALOG_CLASS: Dict[str, Tuple[str, str]] = {
    "BFE": ("alu", "no pipes.json entry on any arch (not in the sm_75+ "
                   "catalogs); kept as alu"),
    "BFI": ("alu", "no pipes.json entry on any arch (not in the sm_75+ "
                   "catalogs); kept as alu"),
    "NOP": ("alu", "every catalog gives NOP no execution pipe (NCU counts no "
                   "issue on any pipe); kept as alu"),
    "HGMMA": ("tensor", "pipes.json entry on sm_90a only (warpgroup MMA); "
                        "kept as tensor on the arches with no entry"),
    "IGMMA": ("tensor", "pipes.json entry on sm_90a only (warpgroup MMA); "
                        "kept as tensor on the arches with no entry"),
}

# one copy of mnemonic parsing (sasstext.py); hazards/pipeline call latency.base_opcode
base_opcode = sasstext.base_opcode

_CATALOGS: Dict[str, Tuple[Any, Optional[Dict[str, dict]], str]] = {}


def _catalog_path(arch: Optional[str]) -> Optional[str]:
    """``<sass-isa>/schemas/<canonical arch>/pipes.json``, or None."""
    from rsi_core.arches import canonical_arch
    canon = canonical_arch(arch, alias=True) if arch else None
    if not canon:
        return None
    try:
        from . import _extern
        root = _extern.solver_root()
    except FileNotFoundError:           # rsi_core Unresolved: no checkout
        return None
    return os.path.join(root, "schemas", canon, "pipes.json")


def pipe_catalog(arch: Optional[str]) -> Tuple[Optional[Dict[str, dict]], str]:
    """(``{key: entry}`` with variants folded in, identity) of the arch's pipe catalog, or
    ``(None, reason)``; cached per file and mtime. A cached classification product must
    include the identity (path + sha256)."""
    path = _catalog_path(arch)
    if path is None:
        return None, "no pipe catalog: arch %r or sass-isa unresolved" % (arch,)
    from .statkey import stat_key, still
    mt = stat_key(path)
    if mt is None:
        return None, "no pipe catalog at %s" % path
    hit = _CATALOGS.get(path)
    if hit is not None and hit[0] == mt:
        return hit[1], hit[2]
    import hashlib
    with open(path, "rb") as f:
        raw_bytes = f.read()
    raw = json.loads(raw_bytes)          # malformed JSON raises: fail closed
    idx: Dict[str, dict] = {}
    for k, v in raw.items():             # the timing resolver's own folding
        if isinstance(v, dict) and not k.startswith("_"):
            idx[k] = v
            for var in v.get("variants") or ():
                idx.setdefault(var, v)
    ident = "%s sha256:%s" % (path, hashlib.sha256(raw_bytes).hexdigest())
    if still(path, mt):
        _CATALOGS[path] = (mt, idx, ident)
    return idx, ident


def catalog_entry(cat: Optional[Mapping[str, dict]], mnemonic: str) -> Optional[dict]:
    """The entry for a full mnemonic: the longest dotted key whose modifiers it carries, else
    the root (sass-isa timing/resolve.py ``catalog_entry``'s rule)."""
    if not cat:
        return None
    if isinstance(cat.get(mnemonic), dict):
        return cat[mnemonic]                       # its own key first (F2F.F64.F32)
    parts = mnemonic.split(".")
    root, mods = parts[0], parts[1:]
    have = collections.Counter(mods)

    def in_order(want):
        it = iter(mods)
        return all(any(m == w for m in it) for w in want)
    best, bk = None, None
    for k in cat:
        kp = k.split(".")
        if kp[0] != root or collections.Counter(kp[1:]) - have:
            continue                               # a key's modifiers, with their multiplicity
        # a tie between longest keys: the one whose modifiers keep the form's order
        rank = (len(kp), in_order(kp[1:]))
        if best is None or rank > best:
            best, bk = rank, k
    return cat[bk] if bk else None


def _mnemonic(sass: str) -> str:
    t = sasstext.strip_guard(sass)
    tok = t.split(None, 1)[0] if t else ""
    return tok.split("?", 1)[0].rstrip(";")


def classify(sass: str, arch: Optional[str]) -> str:
    """Latency class of an instruction on ``arch``, or ``"unknown"`` (to be surfaced) when
    neither the arch's catalog nor the behaviour table places it; never guessed from
    another arch."""
    cat, ident = pipe_catalog(arch)
    return _classify_in(_mnemonic(sass), cat, ident)


#: (catalog identity, mnemonic) -> class: a kernel repeats few mnemonics
_CLASS_MEMO: Dict[Tuple[str, str], str] = {}


def _classify_in(mn: str, cat: Optional[Mapping[str, dict]], ident: str) -> str:
    root = mn.split(".", 1)[0]
    beh = _BEHAVIOUR_CLASS.get(root)
    if beh is not None:
        return beh
    if cat is None or root in _UNCLASSIFIED:
        return "unknown"
    key = (ident, mn)
    hit = _CLASS_MEMO.get(key)
    if hit is not None:
        return hit
    ent = catalog_entry(cat, mn) or {}
    # a pipe_control entry keeps its pre-control label in scheduling_pipe
    pipe = ent.get("scheduling_pipe", ent.get("pipe"))
    if ent.get("scheduling_held"):
        # a latency class follows the arch's own measured pipe over the floor readers' copied
        # label (sm_100a's FP64 forms, E0580)
        pipe = ent.get("pipe")
    law = ent.get("law_label") if isinstance(ent.get("law_label"), dict) else {}
    if law.get("agrees") is False and law.get("status") in ("CONFIRMED", "measured") \
            and law.get("pipe"):
        # ...and the arch's own measured law rule over the copied label (E0079 / E0137)
        pipe = law["pipe"]
    cls = _PIPE_CLASS.get(str(pipe or ""))
    if cls is None:
        kept = _NO_CATALOG_CLASS.get(root)
        cls = kept[0] if kept else "unknown"
    if len(_CLASS_MEMO) > 65536:
        _CLASS_MEMO.clear()
    _CLASS_MEMO[key] = cls
    return cls


def _load_width_delta(arch: Optional[str], sass: str,
                      width_deltas: Optional[Mapping[int, int]] = None) -> int:
    if not arch or base_opcode(sass) != "LDG":
        return 0
    from rsi_core.arches import canonical_arch
    from .pipemodel import timing
    canon = canonical_arch(arch, alias=True)
    if width_deltas is not None and not width_deltas:
        return 0
    T = timing()
    if width_deltas is not None:
        return width_deltas.get(T.load_width(_mnemonic(sass)), 0)
    return T.load_width_delta(canon, _mnemonic(sass))


def classify_records(recs: Sequence[Dict[str, Any]], arch: Optional[str], *,
                     width_deltas: Optional[Mapping[int, int]] = None) -> None:
    """Fill the class and LDG width excess for the model, using a supplied build snapshot."""
    cat, ident = pipe_catalog(arch)
    for r in recs:
        if not r.get("cls"):
            r["cls"] = _classify_in(_mnemonic(str(r.get("sass", ""))), cat, ident)
        delta = _load_width_delta(arch, str(r.get("sass", "")), width_deltas)
        if delta:
            r["load_width_delta"] = delta
        else:
            r.pop("load_width_delta", None)


_DRAM_SILICON_CY = 507

_DRAM_DC_CY = 896

def cache_level_options(table: Mapping[str, LatencyClass],
                        arch: Optional[str] = None,
                        cal_dir: Optional[str] = None) -> dict:
    """Return the L2 and DRAM latency choices for global memory."""
    mg = table.get("memory_global") or default_class_table()["memory_global"]
    dc = datacenter_arch(arch)
    l1_reason = "No single L1-hit latency applies to every load width."
    dram = {"available": True, "load_width_cost": False,
            "completion": _DRAM_DC_CY if dc else _DRAM_SILICON_CY,
            "read_release": mg.read_release,
            "provenance": "seed:sass_isa sm_103a silicon" if dc else "seed:sass_isa sm_120 silicon",
            "label": "DRAM"}
    return {
        "class": "memory_global",
        "baseline": "l2",
        "note": ("These are calibration inputs for memory_global. The model accepts a 32-bit "
                 "global load latency in cycles and adds the measured LDG width cost."),
        "levels": {
            "l2": {"available": True,
                   "load_width_cost": mg.load_width_cost,
                   "completion": mg.completion,
                   "read_release": mg.read_release,
                   "provenance": mg.provenance,
                   "label": "L2 hit (baseline)"},
            "dram": dram,
            "l1": {"available": False,
                   "load_width_cost": True,
                   "refusal": l1_reason,
                   "label": "L1 hit"},
        },
    }


def _arch_base(a) -> str:
    m = re.match(r"(sm_\d+)", str(a or ""))
    return m.group(1) if m else ""


def prov_kind(prov: Optional[str], arch: Optional[str] = None) -> str:
    """Trust tier for a class-table latency: ``measured``, ``observed``, ``borrowed``,
    ``assumption``, ``unmeasured``, or ``estimate``."""
    p = str(prov or "")
    if p.startswith(UNMEASURED_PREFIX):
        return "unmeasured"
    if p.startswith("UI what-if") or p.startswith("IDEAL what-if"):
        return "assumption"
    m = re.match(r"(?:measured:sass_isa|seed:sass_isa)\s+(sm_\d+\w*)\s+silicon", p)
    if m:
        if arch and _arch_base(m.group(1)) != _arch_base(arch):
            return "borrowed"
        return "observed"
    if p.startswith("measured:") or re.match(r"measured-[\w.-]+:", p):
        return "measured"
    return "estimate"

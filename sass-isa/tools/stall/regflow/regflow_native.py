"regflow's native passes: libregflow (Rust, sass-isa/native/regflow) answers regflow's hot passes."

import array
import collections
import hashlib
import importlib
import itertools
import os
import re
import sys
import tempfile
import threading
import weakref
from pathlib import Path

#: LEGACY: the REGFLOW_NATIVE values; unset or empty is "1"
MODES = ("0", "1", "auto", "shadow", "shadow-strict")
ABI = 9          # 9: opaque RegflowKernel, multi-file src_hash, rename/mobility/pairs/depcheck
CRATE = Path(__file__).resolve().parents[3] / "native" / "regflow"

#: The objects the Rust re-implements: the passes' Python bodies, the class whose fields the webs fill
#: (Web, its initializer included), and the helpers and methods whose behaviour the Rust holds, each by
#: name ("Class.method"; a whole class would also stamp its class-level caches). A helper the Rust follows
#: and this list leaves out can change without the library noticing.
PORTED = (
    ("regflow.oracle", ("_parse_plr_py", "_parse_hex_py")),
    ("regflow.oracle_gate", ("_compare_function_py",)),
    ("regflow.liveness", ("_webs_py", "_backward", "_check_structural_py", "_definitions", "Web",
                          "WebLiveRows.live_out", "WebLiveRows.runs", "WebLiveRows.rows_live_in",
                          "WebLiveFlips.live_in", "WebLiveFlips.live_out", "WebLiveFlips._runs_of")),
    ("regflow.program", ("units_of", "name_of", "names_of", "class_of", "Inst.owner_of")),
    ("regflow.rename", ("_batch_masks_py", "_rename_query_py", "_renames_all_py", "_name_key",
                        "KernelAnalysis._closure", "KernelAnalysis._qual_points", "KernelAnalysis._live_excl",
                        "KernelAnalysis.web_unit_masks", "KernelAnalysis._closed_loop_ok")),
    ("regflow.mobility", ("_mobility_scan_py", "_discharge_py", "_move_seq",
                          "MobilityAnalysis.__init__", "MobilityAnalysis._reg_edges",
                          "MobilityAnalysis._keeps_false_deps", "MobilityAnalysis._blocking",
                          "MobilityAnalysis._dropped", "MobilityAnalysis._edge_record",
                          "MobilityAnalysis._edge_candidates", "_Discharge.edge", "_Discharge.compose")),
    # _verify_line, _verify_expected and _closed_loop_ok: mobility_discharge's closed-loop check copies them
    ("regflow.pairs", ("_solve_groups_py", "make_member", "_shift", "compose_rewrites", "_verify_line",
                       "_verify_expected")),
    ("regflow.memdeps", ("ordered",)),
    ("regflow.depcheck", ("_reaching_edges_py",)),
    ("sass_sched.cfg", ("run_dataflow", "rederive", "_rpo_multi")),
)
#: The shared helpers a Python body calls through its own module's name for them (module, name, home).
READS = (
    ("regflow.liveness", "run_dataflow", "sass_sched.cfg"),
    ("regflow.liveness", "units_of", "regflow.program"),
    ("regflow.liveness", "rederive", "sass_sched.cfg"),
    ("regflow.oracle_gate", "units_of", "regflow.program"),
    ("regflow.rename", "units_of", "regflow.program"),
    ("regflow.depcheck", "run_dataflow", "sass_sched.cfg"),
    ("regflow.depcheck", "units_of", "regflow.program"),
)
#: Module constants the Rust holds as literals, with the values it holds (as cfgwalk_native.BAKED).
BAKED = {
    "regflow.oracle": {
        "_LIVE_MARK": {":": 0, "v": 1, "x": 2, "^": 3},
        "NAME2PFX": {"GPR": "R", "PRED": "P", "UGPR": "UR", "UPRED": "UP"},
        "BEFORE": (1, 1, 1, 0),
        "_LABEL_REF_RE": re.compile(r"`\((\.L[A-Za-z0-9_$.]+)\)"),
        "_LABEL_DEF_RE": re.compile(r"^(\.L[A-Za-z0-9_$.]+):"),
        "_INSN_ADDR_RE": re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/"),
        "_TEXT_MARKER_RE": re.compile(r"\.text\.(\S+?)\s"),
        "_HEX_PAIR_RE": re.compile(r"/\* (0x[0-9a-f]{16}) \*/"),
    },
    "regflow.oracle_gate": {
        "AFTER_LIVE_MARKS": (1, 0, 0, 0),
        "WRITE_EVENT_MARKS": (0, 0, 1, 1),
        "ALL_MASK": (1 << 524) - 1,
    },
    "regflow.program": {
        "N_UNITS": 524,
        "ALL_MASK": (1 << 524) - 1,
        "R1_UNIT": 1,
        "CLASS_BASE": {"R": 0, "UR": 255, "P": 510, "UP": 517},
        "CLASS_SIZE": {"R": 255, "UR": 255, "P": 7, "UP": 7},
        "CLASS_ORDER": ("R", "UR", "P", "UP"),
    },
    "regflow.memdeps": {"RELAXATIONS": ("load-over-store",)},
    "regflow.liveness": {"ENTRY": -1},
    "sass_sched.cfg": {"EDGE_KINDS": ("ft", "brft", "br", "bsync", "sync", "call", "back")},
}
W524 = 9         # u64 words of one 524-unit bitset
MAX_REPROS = 20  # LEGACY: shadow mismatches saved per process

_CLASS_CODE = {"R": 0, "UR": 1, "P": 2, "UP": 3}
_CODE_CLASS = ("R", "UR", "P", "UP")
_EDGE_KIND_TO_CODE = {"back": 0, "br": 1, "brft": 2, "bsync": 3, "call": 4, "ft": 5, "sync": 6}
_CODE_TO_EDGE_KIND = ("back", "br", "brft", "bsync", "call", "ft", "sync")
_MEM_CLS_TO_CODE = {
    "non_mem": 0,
    "plain_load": 1,
    "store": 2,
    "atomic": 3,
    "tma_async": 4,
    "fence_like": 5,
    "opaque_mem": 6,
}
_CODE_TO_MEM_CLS = (
    "non_mem",
    "plain_load",
    "store",
    "atomic",
    "tma_async",
    "fence_like",
    "opaque_mem",
)
_MOB_EDGE_KINDS = ("raw", "war", "waw", "mem")


def _fresh_lock(make=threading.Lock):
    """A lock that is free in a forked child (rsi_core.forksafe), as native_lib's."""
    lock = make()
    try:
        from rsi_core import forksafe
    except ImportError:
        return lock
    return forksafe.fresh(lock)


_LOCK = _fresh_lock()
_LIB = None      # the loader (native_lib.Library), made on first use so mode 0 never imports ctypes
_STATS = None
_FALLBACKS = collections.Counter()  # LEGACY: the calls per pass handed to the Python body
_FALLBACK_LOCK = _fresh_lock(threading.RLock)
_PASS_LOCK = _fresh_lock(threading.RLock)   # held around every native pass (answer)
_REPROS = 0
FIX = "run `make regflow-native`, or set REGFLOW_NATIVE=0 for the legacy Python passes"

# Resident kernel handle tables (populated only when mode() != "0")
_KERNELS = {}           # id(program) -> (weakref.ref(program), id(cfg), _KernelHandle)
_LIVENESS_BY_CFG = {}   # id(cfg) -> weakref.ref(liveness)


class Refused(Exception):
    """The library does not answer this call: an input it cannot answer exactly (``bound:``), a patch
    (``patched:``), or a library that cannot run."""


class Raises(Exception):
    """The library's answer is that Python raises ``args[0]`` for this input."""


class Fallback(Exception):
    """LEGACY: the library hands this input to the pass's Python body (code 3)."""


#: answer()'s answer when the pass's Python body is to answer the call (Fallback)
PYTHON = object()


class Unusable(RuntimeError):
    """The library is missing, stale, patched or failing, or cannot answer this input, while
    REGFLOW_NATIVE asks for it; or REGFLOW_NATIVE holds no mode."""


def mode():
    """LEGACY: the REGFLOW_NATIVE knob. An unknown value raises Unusable, which every catch
    around the passes lets through, so it never reads as a failed analysis."""
    v = (os.environ.get("REGFLOW_NATIVE") or "").strip().lower()
    if not v:
        return "1"
    if v not in MODES:
        raise Unusable("REGFLOW_NATIVE=%r: expected unset or one of %s" % (v, ", ".join(MODES)))
    return v


def run(site, python, *args):
    """Pass ``site``'s answer for ``args``: the library's. A library that cannot answer raises
    Unusable, never a quiet Python answer."""
    m = mode()
    if m == "0":
        return python(*args)
    if m.startswith("shadow"):
        return _shadow(m, site, python, args)
    nat, why = answer(site, *args)
    if nat is PYTHON:
        with _FALLBACK_LOCK:
            _FALLBACKS[site] += 1
        return python(*args)
    stats().note(m, site, why)
    if why is not None:
        raise Unusable(_unusable(site, why))
    if isinstance(nat, Exception):
        raise nat
    return nat


def fallbacks():
    """LEGACY: the calls per pass the library handed to the Python body, this process."""
    with _FALLBACK_LOCK:
        return dict(_FALLBACKS)


def _unusable(site, why):
    if why.startswith("native %s failed" % site):
        return "libregflow %s; set REGFLOW_NATIVE=0 for the legacy Python passes" % why
    if why.startswith("bound:"):
        return ("libregflow cannot answer this input exactly as Python does (%s); set REGFLOW_NATIVE=0 "
                "to answer it with the legacy Python passes" % why)
    if why.startswith("patched:"):
        return ("libregflow does not match this process's regflow code (%s): restart the process after "
                "a code change, or port the change to lib.rs and regflow_native.BAKED, then "
                "`regflow_native.py --write` and `make regflow-native`; REGFLOW_NATIVE=0 runs the legacy "
                "Python passes" % why)
    return "libregflow is missing or stale: %s (%s)" % (FIX, why)


def answer(site, *args):
    """(the library's answer, None), or (None, why it did not answer); never raises an Exception. One pass
    at a time per process: a resident RegflowKernel is shared by every pass on its program and ctypes drops
    the GIL during a call, so a webs rebuild in one thread would free what a rename query reads in another."""
    try:
        with _PASS_LOCK:
            return _PASSES[site](_loaded(), *args), None
    except Refused as e:
        return None, str(e)
    except Raises as e:
        return e.args[0], None
    except Fallback:
        return PYTHON, None
    except Exception as e:  # noqa: BLE001 -- run decides what a failure means in this mode
        return None, "native %s failed: %s: %s" % (site, type(e).__name__, e)


def stats():
    """Answered calls and refusals per pass, this process (native_lib.Stats)."""
    global _STATS
    if _STATS is None:
        import native_lib
        with _LOCK:
            if _STATS is None:
                _STATS = native_lib.Stats("regflow")
    return _STATS


# -- loading and the stamp ------------------------------------------------------------------------


def _module(name):
    m = sys.modules.get(name)
    if (m is not None and not getattr(getattr(m, "__spec__", None), "_initializing", False)
            and sys.modules.get(name) is m):
        return m
    return importlib.import_module(name)


def changed():
    """The BAKED constants that differ from the Rust's literals and the READS names that are not their
    helper, as 'module.NAME'; empty while the library may answer."""
    out = ["%s.%s" % (m, n) for m, vals in BAKED.items() for n, v in vals.items()
           if getattr(_module(m), n, None) != v]
    out += ["%s.%s" % (m, n) for m, n, home in READS
            if getattr(_module(m), n, None) is not getattr(_module(home), n, None)]
    return out


def _crate_src_hash(crate):
    """SHA-256 over Cargo.toml, Cargo.lock, build.rs, and src/**/*.rs as build.rs computes it."""
    import native_lib
    crate = Path(crate)
    src_dir = crate / "src"
    if not src_dir.is_dir():
        return None
    files = {}
    for top in ("Cargo.toml", "Cargo.lock", "build.rs"):
        p = crate / top
        if p.is_file():
            files[top.encode("utf-8")] = p
    native_lib._sources(src_dir, "src", (), files)
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel].read_bytes()
        h.update(rel + b"\0" + len(data).to_bytes(8, "little") + data + b"\0")
    return h.hexdigest()


def loader():
    """The library's loader: native_lib.Library, binding the symbols and checking lib.rs bytes,
    multi-file crate src hash, ABI, REF_SHA, BAKED, and READS live."""
    global _LIB
    if _LIB is None:
        import native_lib

        class _Loader(native_lib.Library):
            def _load(self, p, *, key=None):
                import ctypes
                if not p.is_file():
                    return (None, "no native library at %s (make %s-native)" % (p, self.name))
                try:
                    lib = ctypes.CDLL(str(p))
                    lib.regflow_abi.restype = ctypes.c_uint32
                    lib.regflow_ref_sha.argtypes = [ctypes.c_char_p]
                    stale = None

                    # Check the src/lib.rs bytes the library embeds.
                    bytes_fn = getattr(lib, "regflow_src_bytes", None) or getattr(lib, "regflow_src")
                    bytes_fn.restype = ctypes.POINTER(ctypes.c_uint8)
                    bytes_fn.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
                    n_src = ctypes.c_size_t()
                    built = ctypes.string_at(bytes_fn(ctypes.byref(n_src)), n_src.value)
                    here = self.crate / "src" / "lib.rs"
                    if here.is_file() and here.read_bytes() != built:
                        stale = ("native library built from another lib.rs than %s (make %s-native)"
                                 % (here, self.name))

                    # Check multi-file crate source hash (Cargo.toml, Cargo.lock, build.rs, src/**/*.rs).
                    hash_fn = getattr(lib, "regflow_src_hash", None)
                    if hash_fn is not None:
                        hash_fn.argtypes = [ctypes.c_char_p]
                        hash_fn.restype = None
                        src_buf = ctypes.create_string_buffer(65)
                        hash_fn(src_buf)
                        built_hash = src_buf.value.decode("ascii", errors="replace")
                        want_hash = _crate_src_hash(self.crate)
                        if want_hash is not None and built_hash != want_hash:
                            stale = ("native library built from another source tree than %s "
                                     "(make %s-native)" % (self.crate, self.name))

                    buf = ctypes.create_string_buffer(65)
                    lib.regflow_ref_sha(buf)
                    sha = buf.value.decode()
                    objs = self._objs()
                    want = self.ref_sha(objs)
                    abi = lib.regflow_abi()
                    if stale:
                        return (None, stale)
                    if abi != self.abi:
                        return (None, "native library ABI %d, this module %d" % (abi, self.abi))
                    if want is None:
                        return (None, "patched: a ported object is a wrapper, not the module's own, "
                                "or its source is unreadable")
                    if sha != want:
                        return (None, "native library ported from %s, the Python walk is %s "
                                "(port the change, then --write)" % (sha[:12], want[:12]))
                    stamped = tuple(
                        (mod, {n: native_lib._snap(o) for n, o in os_.items()}) for mod, os_ in objs)
                    if key is not None:
                        self._stamps[key] = stamped
                    self._stamped = stamped
                    _bind(lib)
                    return (lib, None)
                except Exception as e:  # noqa: BLE001 -- any failure: Python runs
                    return (None, "native library failed to load: %s: %s" % (type(e).__name__, e))

            def load(self):
                try:
                    got = super().load()
                except Exception as e:  # noqa: BLE001 -- an unreadable path raises from is_file
                    got = (None, "native library unreadable at %s: %s: %s"
                           % (self.lib_env() or "the default path", type(e).__name__, e))
                if got[0] is None and got[1].startswith("patched"):
                    with self._lock:
                        self._loaded.pop(self._key(), None)
                return got

            def live_ok(self):
                return super().live_ok() and not changed()

        with _LOCK:
            if _LIB is None:
                _LIB = _Loader("regflow", CRATE, ABI, lambda: os.environ.get("REGFLOW_NATIVE_LIB"),
                               [((lambda m=m: _module(m)), ns) for m, ns in PORTED])
    return _LIB


def library():
    """(the loaded library, None) or (None, why not)."""
    return loader().load()


def ref_sha():
    """The stamp this tree asks of the library (REF_SHA), or None when a PORTED object is unreadable."""
    return loader().ref_sha()


def live_ok():
    return loader().live_ok()


def _loaded():
    """The library, checked live once per call; raise Refused when it cannot answer."""
    lib, why = library()
    if lib is None:
        raise Refused(why)
    if not loader().live_ok():
        raise Refused("patched: a ported object, a READS name or a BAKED constant changed: %s"
                      % (", ".join(changed()) or "a ported object"))
    return lib


def _bind(lib):
    import ctypes
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    sz_p = ctypes.POINTER(ctypes.c_size_t)
    vp = ctypes.c_void_p
    outs = [ctypes.POINTER(u64_p), sz_p, ctypes.POINTER(u8_p), sz_p]
    lib.regflow_free.restype = None
    lib.regflow_free.argtypes = [u64_p, ctypes.c_size_t, u8_p, ctypes.c_size_t]
    for name in ("regflow_parse_plr", "regflow_parse_hex"):
        getattr(lib, name).restype = ctypes.c_int32
        getattr(lib, name).argtypes = [ctypes.c_char_p, ctypes.c_size_t] + outs
    for name in ("regflow_compare_oracle", "regflow_webs", "regflow_backward",
                 "regflow_check_structural", "regflow_cfg_rederive", "regflow_reaching_edges"):
        getattr(lib, name).restype = ctypes.c_int32
        getattr(lib, name).argtypes = [u64_p, ctypes.c_size_t] + outs
    for name in ("regflow_solve_groups", "regflow_kernel_new"):
        getattr(lib, name).restype = ctypes.c_int32
        getattr(lib, name).argtypes = [u64_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t] + outs
    lib.regflow_kernel_free.restype = None
    lib.regflow_kernel_free.argtypes = [vp]
    lib.regflow_kernel_set_unresolved.restype = ctypes.c_int32
    lib.regflow_kernel_set_unresolved.argtypes = [vp]
    for name in ("regflow_kernel_check_structural", "regflow_kernel_webs",
                 "regflow_kernel_batch_masks", "regflow_kernel_reaching_edges"):
        getattr(lib, name).restype = ctypes.c_int32
        getattr(lib, name).argtypes = [vp] + outs
    for name in ("regflow_kernel_backward", "regflow_kernel_renames_all_prep",
                 "regflow_kernel_set_mobility", "regflow_kernel_discharge_prep"):
        getattr(lib, name).restype = ctypes.c_int32
        getattr(lib, name).argtypes = [vp, u64_p, ctypes.c_size_t] + outs
    lib.regflow_kernel_rename_query.restype = ctypes.c_int32
    lib.regflow_kernel_rename_query.argtypes = [
        vp, u64_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t] + outs
    lib.regflow_kernel_mobility_scan.restype = ctypes.c_int32
    lib.regflow_kernel_mobility_scan.argtypes = [
        vp, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint8] + outs


# -- the FFI --------------------------------------------------------------------------------------


def _copy(p, nbytes):
    """A bytearray copy of the library's ``nbytes`` at ``p``."""
    import ctypes
    buf = bytearray(nbytes)
    if nbytes:
        ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), p, nbytes)
    return buf


def _ffi(lib, name, data, read, *pre_args):
    """Call ``lib.<name>(..., &p64, &n64, &p8, &n8)``, copy out & free before ``read`` runs."""
    import ctypes
    p64 = ctypes.POINTER(ctypes.c_uint64)()
    n64 = ctypes.c_size_t()
    p8 = ctypes.POINTER(ctypes.c_uint8)()
    n8 = ctypes.c_size_t()
    fn = getattr(lib, name)
    if data is not None:
        if isinstance(data, bytes):
            pre_args = (data, len(data))
        else:
            addr, n = data.buffer_info()
            pre_args = (ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint64)), n)
    try:
        code = fn(*pre_args, ctypes.byref(p64), ctypes.byref(n64), ctypes.byref(p8),
                  ctypes.byref(n8))
        words = _copy(p64, 8 * n64.value)
        text = _copy(p8, n8.value)
    finally:
        if p64 or p8:
            lib.regflow_free(p64, n64.value, p8, n8.value)
    if code not in (0, 2):
        why = text.decode(errors="replace") or "native code %d" % code
        raise {1: Refused, 3: Fallback}.get(code, RuntimeError)(why)
    return read(code, memoryview(words).cast("Q"), text)


def _u64_ptr(arr):
    import ctypes
    if len(arr) == 0:
        return ctypes.POINTER(ctypes.c_uint64)(), 0
    addr, n = arr.buffer_info()
    return ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint64)), n


def _index_error(text):
    """A code 2: Python's IndexError, with its message."""
    raise Raises(IndexError(text.decode().partition("IndexError: ")[2]))


def _words(head):
    try:
        return array.array("Q", head)
    except (OverflowError, TypeError) as e:
        raise Refused("bound: a count or index outside u64: %s" % e)


def _bits(arr, values):
    """Append each value as 9 little-endian u64 words; a value that is no int in range refuses."""
    try:
        arr.frombytes(b"".join(x.to_bytes(8 * W524, "little") for x in values))
    except (OverflowError, TypeError, AttributeError) as e:
        raise Refused("bound: a bitset past %d bits or not an int: %s" % (64 * W524, e))


def _distinct(arr, columns):
    """Append each row's index into the distinct values of ``columns``, then those values as 9 words."""
    if not set(map(type, itertools.chain.from_iterable(columns))) <= {int, bool}:
        raise Refused("bound: a bitset that is not an int")
    index = {value: at for at, value in enumerate(dict.fromkeys(itertools.chain.from_iterable(columns)))}
    arr.extend(_words(map(index.__getitem__, itertools.chain.from_iterable(columns))))
    _bits(arr, index)
    return index


def _text(text):
    if not isinstance(text, str):
        raise Refused("bound: the text is a %s, not a str" % type(text).__name__)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as e:
        raise Refused("bound: the text does not encode: %s" % e)


def _blocks_partition(blocks, n):
    """Whether ``blocks`` cover rows 0..n in order, each once."""
    at = 0
    for s, e in blocks:
        if s != at or e < s:
            return False
        at = e
    return at == n


def _edges(edges, nb):
    """Offsets and targets of one edge map ({block: [(block, kind)]})."""
    off, data = [0], []
    for b in range(nb):
        data.extend(v for v, _k in edges[b] if 0 <= v < nb)
        off.append(len(data))
    return off + data


# -- resident RegflowKernel lifecycle -------------------------------------------------------------


class _KernelHandle:
    __slots__ = (
        "ptr", "free_fn", "n", "nb", "distinct_index", "kill", "has_liveness", "has_webs",
        "live_snap", "mob_key", "_finalizer", "__weakref__",
    )

    def __init__(self, ptr, free_fn, n, nb, distinct_index, kill):
        self.ptr = ptr
        self.free_fn = free_fn
        self.n = n
        self.nb = nb
        self.distinct_index = distinct_index
        self.kill = kill    # the per-row kill bitsets the kernel was built with
        self.has_liveness = False
        self.has_webs = False
        self.live_snap = None
        self.mob_key = None
        self._finalizer = weakref.finalize(self, free_fn, ptr)


def register_liveness(lv):
    """Record ``lv`` by ``id(lv.cfg)`` so backward/check_structural can share one RegflowKernel."""
    cid = id(lv.cfg)
    _LIVENESS_BY_CFG[cid] = weakref.ref(lv)
    weakref.finalize(lv, _LIVENESS_BY_CFG.pop, cid, None)


def _liveness_for_cfg(cfg):
    ref = _LIVENESS_BY_CFG.get(id(cfg))
    if ref is None:
        return None
    lv = ref()
    if lv is None or lv.cfg is not cfg:
        return None
    return lv


def _is_real_program(program):
    from regflow.program import Program
    return isinstance(program, Program)


def _build_kernel(lib, program, cfg, gen=None, kill=None):
    """Construct an opaque RegflowKernel in Rust for ``program`` and ``cfg``."""
    n = program.n
    nb = len(cfg.blocks)
    if len(cfg.rpo) != nb or not _blocks_partition(cfg.blocks, n):
        raise Refused("bound: the blocks or the RPO do not cover the function once, in order")
    insts = program.insts
    if len(insts) != n:
        raise Refused("bound: insts length mismatch")
    if gen is None:
        gen = [x.gen for x in insts]
    if kill is None:
        kill = [x.kill for x in insts]

    entries = set(cfg.entries)
    flags = [
        (1 if x.barrier else 0)
        | (2 if x.poison else 0)
        | (4 if x.kills else 0)
        | (8 if x.opaque else 0)
        | (16 if x.unknown else 0)
        | (32 if x.exact else 0)
        for x in insts
    ]
    reads_col = [x.reads for x in insts]
    writes_col = [x.writes for x in insts]
    orig_kill_col = [x.kill for x in insts]
    cols = (reads_col, writes_col, gen, kill, orig_kill_col)
    if not set(map(type, itertools.chain.from_iterable(cols))) <= {int, bool}:
        raise Refused("bound: a bitset that is not an int")
    dindex = {v: at for at, v in enumerate(dict.fromkeys(itertools.chain.from_iterable(cols)))}

    reg_counts = [len(x.regs) for x in insts]
    n_regs_total = sum(reg_counts)
    name_chunks = []
    name_off = 0
    reg_payload = []
    for x in insts:
        for rn, attr in x.regs.items():
            rb = rn.encode("utf-8")
            ru = sorted(attr.read_units)
            wu = sorted(attr.write_units)
            reg_payload.extend((
                _CLASS_CODE[attr.kind], attr.base, attr.width, attr.align,
                name_off, len(rb), len(ru), len(wu),
            ))
            reg_payload.extend(ru)
            reg_payload.extend(wu)
            name_chunks.append(rb)
            name_off += len(rb)

    arr = _words([
        n, nb, *(x for se in cfg.blocks for x in se), *cfg.rpo,
        *(1 if b in entries else 0 for b in range(nb)),
        *_edges(cfg.pred, nb), *_edges(cfg.succ, nb),
        *flags,
    ])
    arr.extend(_words(map(dindex.__getitem__, itertools.chain.from_iterable(cols))))
    arr.extend(_words(reg_counts))
    arr.append(n_regs_total)
    arr.extend(_words(reg_payload))
    _bits(arr, dindex)
    name_bytes = b"".join(name_chunks)

    ptr_u64, n_u64 = _u64_ptr(arr)
    handle_val = _ffi(
        lib, "regflow_kernel_new", None,
        lambda _code, a, _t: int(a[0]),
        ptr_u64, n_u64, name_bytes, len(name_bytes),
    )
    h = _KernelHandle(handle_val, lib.regflow_kernel_free, n, nb, dindex, list(kill))
    pid = id(program)
    _KERNELS[pid] = (weakref.ref(program), id(cfg), cfg, h)
    weakref.finalize(program, _KERNELS.pop, pid, None)
    return h


def _kernel_for(program, cfg):
    entry = _KERNELS.get(id(program))
    if entry is None:
        return None
    pref, cid, cfg_ref, h = entry
    if pref() is program and cid == id(cfg) and cfg_ref is cfg and h.n == program.n:
        return h
    return None


def _ensure_ka_kernel(lib, ka):
    p = ka.program
    cfg = ka.liveness.cfg
    h = _kernel_for(p, cfg)
    if h is None:
        lv = ka.liveness
        gen = None
        kill = None
        if not lv.unresolved:
            gen = []
            for i, inst in enumerate(p.insts):
                v = None if lv._callret_gen is None else lv._callret_gen.get(i)
                if v is None:
                    v = lv._sys_gen.get(i, inst.gen)
                gen.append(v)
            kill = [inst.kill | lv._elect_kill.get(i, 0) for i, inst in enumerate(p.insts)]
        h = _build_kernel(lib, p, cfg, gen=gen, kill=kill)
    if not h.has_liveness:
        lv = ka.liveness
        if lv.unresolved:
            rc = lib.regflow_kernel_set_unresolved(h.ptr)
            if rc != 0:
                raise RuntimeError("regflow_kernel_set_unresolved failed: %d" % rc)
            h.has_liveness = True
            h.live_snap = (list(lv.live_in), list(lv.live_out))
        else:
            def _read(_code, a, ids):
                return _decode_backward(a, ids, h.n, h.nb, cfg.rpo)
            p_empty = _u64_ptr(array.array("Q"))
            _bi, _bo, li, lo = _ffi(lib, "regflow_kernel_backward", None, _read, h.ptr, *p_empty)
            h.has_liveness = True
            h.live_snap = (li, lo)
    if not h.has_webs:
        _ffi(lib, "regflow_kernel_webs", None, lambda _c, _a, _t: None, h.ptr)
        h.has_webs = True
    return h


# -- the passes -----------------------------------------------------------------------------------


def parse_plr(lib, text):
    """oracle._parse_plr_py's answer."""
    return _ffi(lib, "regflow_parse_plr", _text(text), _read_plr)


def _read_plr(code, a, text):
    if code == 2:
        _index_error(text)
    s = text.decode()
    funcs = {}
    pos = 1
    for _ in range(a[0]):
        name_off, name_len, n_regs, n_insts, n_rows = a[pos:pos + 5]
        pos += 5
        regs = []
        for _ in range(n_regs):
            regs.append(s[a[pos]:a[pos] + a[pos + 1]])
            pos += 2
        insts = []
        for _ in range(n_insts):
            insts.append((a[pos], s[a[pos + 1]:a[pos + 1] + a[pos + 2]]))
            pos += 3
        addrs = a[pos:pos + n_rows].tolist()
        off = a[pos + n_rows:pos + 2 * n_rows + 1].tolist()
        base = pos + 2 * n_rows + 2
        rows = {addrs[r]: a[base + off[r]:base + off[r + 1]].tolist() for r in range(n_rows)}
        pos = base + a[base - 1]
        funcs[s[name_off:name_off + name_len]] = {"regs": regs, "rows": rows, "insts": insts}
    return funcs


def parse_hex(lib, text):
    """oracle._parse_hex_py's answer."""
    return _ffi(lib, "regflow_parse_hex", _text(text), _read_hex)


def _read_hex(code, a, text):
    if code == 2:
        _index_error(text)
    s = text.decode()
    funcs = {}
    pos = 1
    for _ in range(a[0]):
        no, nl, ne = a[pos:pos + 3]
        pos += 3
        funcs[s[no:no + nl]] = {a[p]: (a[p + 1], a[p + 2]) for p in range(pos, pos + 3 * ne, 3)}
        pos += 3 * ne
    return funcs


def compare_function(lib, program, liveness, ofunc, sink, cubin, func):
    """oracle_gate._compare_function_py's answer, added to ``sink`` as Python adds it."""
    from regflow import oracle, oracle_gate as og
    regs = ofunc["regs"]
    rows = ofunc["rows"]
    reg_unit = []
    for r in regs:
        u = og.unit_of(r)
        reg_unit.append(None if u in og._EXCLUDED_UNITS else u)
    n_regs = len(reg_unit)
    allones = liveness.unresolved
    n = program.n
    addrs = program.addrs
    insts = program.insts
    live_in = liveness.live_in[:n]
    live_out = liveness.live_out[:n]
    head = [n, n_regs, 0, len(live_in), len(live_out)]
    head.extend((1 << 64) - 1 if u is None else u for u in reg_unit)
    head.extend(addrs)
    head.extend((1 if x.gen == og.ALL_MASK else 0) | (2 if x.root in og._RET_ROOTS else 0) for x in insts)
    row_addrs, row_off, packed = [], [0], []
    seen = set()
    lim = n_regs << 2
    for a in addrs:
        r = rows.get(a)
        if r is None or a in seen:
            continue
        seen.add(a)
        if type(r) is not list:
            raise Fallback("a -plr row of type %s, not a list" % type(r).__name__)
        outside = False
        for p in r:
            if type(p) is not int:
                raise Fallback("a row mark of type %s, not exactly an int" % type(p).__name__)
            outside = outside or not 0 <= p < lim
        if outside:
            r = [p if 0 <= p < lim
                 else ((((p >> 2) + n_regs) << 2) | (p & 3)) if -n_regs <= p >> 2 < 0
                 else (1 << 64) - 1 if not -(1 << 63) <= p >> 2 < 1 << 63
                 else n_regs << 2 for p in r]
        row_addrs.append(a)
        packed.extend(r)
        row_off.append(len(packed))
    head[2] = len(row_addrs)
    arr = _words(head)
    _bits(arr, (x.writes for x in insts))
    _bits(arr, live_in)
    _bits(arr, live_out)
    arr.extend(_words(row_addrs + row_off + packed))

    def read(code, a, msg):
        our_live, oracle_live, points, exact_points, n_missing, n_unders, n_wunders = a[0:7]
        pos = 7
        missing = a[pos:pos + n_missing].tolist()
        pos += n_missing
        unders_raw = [tuple(a[p:p + 4]) for p in range(pos, pos + 4 * n_unders, 4)]
        pos += 4 * n_unders
        writes_raw = [tuple(a[p:p + 3]) for p in range(pos, pos + 3 * n_wunders, 3)]
        unders, exempt = [], []
        ui = wi = 0
        while ui < len(unders_raw) or wi < len(writes_raw):
            i = min(unders_raw[ui][0] if ui < len(unders_raw) else n,
                    writes_raw[wi][0] if wi < len(writes_raw) else n)
            while ui < len(unders_raw) and unders_raw[ui][0] == i:
                _i, u, mk, after = unders_raw[ui]
                unders.append((cubin, func, addrs[i], og.name_of(u), oracle._MARK_CHAR[mk],
                               "after" if after else "before"))
                ui += 1
            while wi < len(writes_raw) and writes_raw[wi][0] == i:
                _i, u, mk = writes_raw[wi]
                if og.exempt_write(insts[i], u, mk):
                    exempt.append((cubin, func, addrs[i], og.name_of(u)))
                else:
                    unders.append((cubin, func, addrs[i], og.name_of(u), oracle._MARK_CHAR[mk], "write"))
                wi += 1
        sink.unders.extend(unders)
        sink.exempt.extend(exempt)
        sink.our_live += our_live
        sink.oracle_live += oracle_live
        sink.points += points
        if allones:
            sink.points_allones += points
        sink.exact_points += exact_points
        if missing:
            sink.rows_missing += len(missing)
            sink.coverage_fails.append((cubin, func, len(missing), n, og._addrs_sha8(missing)))
        if code == 2:
            _index_error(msg)
        return len(unders)

    return _ffi(lib, "regflow_compare_oracle", arr, read)


def _decode_webs(a, flips, n, blocks):
    from regflow.liveness import Web
    nw, n_defs, n_uses, n_br, n_pr = a[0:5]
    d0 = 5 + 4 * nw
    u0 = d0 + n_defs
    r0 = u0 + n_uses
    meta = a[5:d0].tolist()
    defs = a[d0:u0].tolist()
    uses = a[u0:r0].tolist()
    reaches = a[r0:r0 + n_br + n_pr].tolist()
    out, def_items, use_items = [], [], []
    dp = up = 0
    for k in range(len(meta) // 4):
        u, has_entry, nd, nu = meta[4 * k:4 * k + 4]
        w = Web()
        w.id = k
        w.has_entry = bool(has_entry)
        w.units = {u}
        w.defs = [(d, u) for d in defs[dp:dp + nd]]
        w.uses = [(j, u) for j in uses[up:up + nu]]
        w.insts = {d for d, _u in w.defs} | {j for j, _u in w.uses}
        def_items.extend((node, k) for node in w.defs)
        use_items.extend((node, k) for node in w.uses)
        dp += nd
        up += nu
        out.append(w)
    def_items.sort()
    use_items.sort()
    return (out, dict(def_items), dict(use_items), frozenset(reaches[:n_br]), frozenset(reaches[n_br:]),
            *_web_live(flips, n, len(out), blocks))


def webs(lib, program, cfg):
    """liveness._webs_py's answer."""
    n = program.n
    nb = len(cfg.blocks)
    if n == 0:
        if nb:
            raise Raises(KeyError(0))
        return [], {}, {}, frozenset(), frozenset(), *_web_live(bytes(12), 0, 0, [])
    if len(cfg.rpo) != nb or not _blocks_partition(cfg.blocks, n):
        raise Refused("bound: the blocks or the RPO do not cover the function once, in order")

    h = _kernel_for(program, cfg) if _is_real_program(program) else None
    if h is not None:
        res = _ffi(lib, "regflow_kernel_webs", None,
                   lambda _code, a, flips: _decode_webs(a, flips, n, cfg.blocks), h.ptr)
        h.has_webs = True
        return res

    insts = program.insts
    entries = set(cfg.entries)
    arr = _words([n, nb, *(x for se in cfg.blocks for x in se), *cfg.rpo,
                  *(1 if b in entries else 0 for b in range(nb)),
                  *_edges(cfg.pred, nb), *_edges(cfg.succ, nb),
                  *((1 if x.barrier else 0) | (2 if x.poison else 0) for x in insts)])
    _distinct(arr, ([x.reads for x in insts], [x.writes for x in insts], [x.kill for x in insts]))
    return _ffi(lib, "regflow_webs", arr,
                lambda _code, a, flips: _decode_webs(a, flips, n, cfg.blocks))


def _web_live(flips, n, n_webs, blocks):
    from regflow.liveness import WebLiveFlips, WebLiveView
    u32 = array.array("I")
    u32.frombytes(flips)
    offsets = n + n_webs + len(blocks) + 3
    if len(u32) < offsets or len(u32) != offsets + 2 * u32[n] + u32[offsets - 1]:
        raise RuntimeError("a web liveness of %d u32s for %d rows, %d webs and %d blocks"
                           % (len(u32), n, n_webs, len(blocks)))
    live = WebLiveFlips(u32, n, n_webs, list(blocks))
    return WebLiveView(live, False), WebLiveView(live, True)


def _decode_backward(a, ids, n, nb, rpo):
    at = array.array("I")
    at.frombytes(ids)
    raw = a.cast("B")
    size = 8 * W524
    sets = [int.from_bytes(raw[k:k + size], "little") for k in range(0, len(raw), size)]
    if len(at) != 2 * (nb + n):
        raise RuntimeError("a liveness of %d u32s for %d rows and %d blocks" % (len(at), n, nb))
    rows = list(map(sets.__getitem__, at))
    order = list(reversed(rpo))
    return ({b: rows[b] for b in order}, {b: rows[nb + b] for b in order},
            rows[2 * nb:2 * nb + n], rows[2 * nb + n:])


def backward(lib, cfg, gen, kill):
    """liveness._backward's answer over the register units."""
    n = len(gen)
    if n == 0:
        return {}, {}, [], []
    nb = len(cfg.blocks)
    if len(kill) != n or len(cfg.rpo) != nb or not _blocks_partition(cfg.blocks, n):
        raise Refused("bound: the blocks or the RPO do not cover the function once, in order")

    lv = _liveness_for_cfg(cfg)
    h = None
    if lv is not None and _is_real_program(lv.program):
        h = _kernel_for(lv.program, cfg)
        if h is None:
            h = _build_kernel(lib, lv.program, cfg, gen=gen, kill=kill)
            got = _ffi(
                lib, "regflow_kernel_backward", None,
                lambda _c, a, ids: _decode_backward(a, ids, n, nb, cfg.rpo),
                h.ptr, *_u64_ptr(array.array("Q")),
            )
            h.has_liveness = True
            h.live_snap = (list(got[2]), list(got[3]))
            return got
    # the resident kernel answers a solve with its own kill only; any other kill is solved from scratch below
    if h is not None and list(kill) == h.kill and set(map(type, gen)) <= {int, bool}:
        # Override solve (e.g. syscall_crossing): the kernel's table and kill with this gen. Rust adds the extra
        # bitsets for this call only, so new values number from the table's end on every call, in a copy.
        didx = dict(h.distinct_index)
        extra = []
        ov_idx = []
        next_id = len(didx)
        for v in gen:
            idx = didx.get(v)
            if idx is None:
                idx = next_id
                didx[v] = idx
                extra.append(v)
                next_id += 1
            ov_idx.append(idx)
        arr = _words(ov_idx)
        _bits(arr, extra)
        return _ffi(
            lib, "regflow_kernel_backward", None,
            lambda _c, a, ids: _decode_backward(a, ids, n, nb, cfg.rpo),
            h.ptr, *_u64_ptr(arr),
        )

    arr = _words([n, nb, *(x for se in cfg.blocks for x in se), *cfg.rpo, *_edges(cfg.succ, nb)])
    _distinct(arr, (gen, kill))
    return _ffi(lib, "regflow_backward", arr,
                lambda _c, a, ids: _decode_backward(a, ids, n, nb, cfg.rpo))


def check_structural(lib, cfg, live_in, live_out):
    """liveness._check_structural_py's answer."""
    def read(_code, a, _txt):
        cnt = a[0]
        raw = a.cast("B")
        out = []
        pos = 8
        stride = 8 + 8 * W524
        for _ in range(cnt):
            idx = int.from_bytes(raw[pos:pos + 8], "little")
            miss = int.from_bytes(raw[pos + 8:pos + stride], "little")
            out.append((idx, miss))
            pos += stride
        return out

    lv = _liveness_for_cfg(cfg)
    if lv is not None and _is_real_program(lv.program):
        h = _kernel_for(lv.program, cfg)
        if h is not None and h.has_liveness and h.live_snap is not None:
            if live_in == h.live_snap[0] and live_out == h.live_snap[1]:
                return _ffi(lib, "regflow_kernel_check_structural", None, read, h.ptr)

    n = len(live_in)
    nb = len(cfg.blocks)
    if len(live_out) != n or len(cfg.rpo) != nb or not _blocks_partition(cfg.blocks, n):
        raise Refused("bound: liveness arrays or CFG blocks do not match")
    if n == 0:
        return []
    arr = _words([n, nb, *(x for se in cfg.blocks for x in se), *cfg.rpo, *_edges(cfg.succ, nb)])
    _distinct(arr, (live_in, live_out))
    return _ffi(lib, "regflow_check_structural", arr, read)


def cfg_rederive(lib, nb, edges):
    """sass_sched.cfg.rederive's answer."""
    off = [0]
    tgts = []
    kinds = []
    for b in range(nb):
        for v, k in edges[b]:
            kc = _EDGE_KIND_TO_CODE.get(k)
            if kc is None or not (0 <= v < nb):
                raise Refused("bound: unknown edge kind or out-of-range block in cfg_rederive")
            tgts.append(v)
            kinds.append(kc)
        off.append(len(tgts))
    arr = _words([nb, *off, *tgts, *kinds])

    def read(_code, a, _txt):
        nb_out = int(a[0])
        pos = 1
        rpo = a[pos:pos + nb_out].tolist()
        pos += nb_out
        n_ent = int(a[pos])
        pos += 1
        entries = tuple(a[pos:pos + n_ent].tolist())
        pos += n_ent
        n_back = int(a[pos])
        pos += 1
        back = frozenset((int(a[pos + 2 * k]), int(a[pos + 2 * k + 1])) for k in range(n_back))
        pos += 2 * n_back
        succ_off = a[pos:pos + nb_out + 1].tolist()
        pos += nb_out + 1
        n_succ = succ_off[nb_out]
        succ = {}
        for b in range(nb_out):
            s0, s1 = succ_off[b], succ_off[b + 1]
            succ[b] = [(int(a[pos + 2 * k]), _CODE_TO_EDGE_KIND[int(a[pos + 2 * k + 1])])
                       for k in range(s0, s1)]
        pos += 2 * n_succ
        pred_off = a[pos:pos + nb_out + 1].tolist()
        pos += nb_out + 1
        pred = {}
        for b in range(nb_out):
            p0, p1 = pred_off[b], pred_off[b + 1]
            pred[b] = [(int(a[pos + 2 * k]), _CODE_TO_EDGE_KIND[int(a[pos + 2 * k + 1])])
                       for k in range(p0, p1)]
        raw_succ = {b: edges[b] for b in range(nb)}
        return raw_succ, rpo, entries, succ, pred, back

    return _ffi(lib, "regflow_cfg_rederive", arr, read)


def batch_masks(lib, ka):
    """rename._batch_masks_py's answer."""
    h = _ensure_ka_kernel(lib, ka)

    def read(_code, a, raw):
        nw, n_dist = int(a[0]), int(a[1])
        buf = a[2:].cast("B")
        size = 8 * W524
        sets = [int.from_bytes(buf[k * size:(k + 1) * size], "little") for k in range(n_dist)]
        forb = [0] * nw
        bar = [False] * nw
        poi = [False] * nw
        for k in range(nw):
            base = 6 * k
            id_k = int.from_bytes(raw[base:base + 4], "little")
            forb[k] = sets[id_k]
            bar[k] = bool(raw[base + 4])
            poi[k] = bool(raw[base + 5])
        return forb, bar, poi

    return _ffi(lib, "regflow_kernel_batch_masks", None, read, h.ptr)


def _decode_rename_item(a, s, pos, ka, inst_idx, reg):
    from regflow.program import name_of
    from regflow.rename import _sub_multi
    (refused, unk_risk, has_web, cls_code, qbase, align, has_chosen, chosen_base,
     delta_u, n_reasons, n_targets, n_rewrites) = a[pos:pos + 12]
    pos += 12
    reasons = []
    for _ in range(n_reasons):
        ro, rl = a[pos], a[pos + 1]
        pos += 2
        reasons.append(s[ro:ro + rl])
    web = None
    if has_web:
        n_ids, n_units, n_defs, n_uses, n_occs = a[pos:pos + 5]
        pos += 5
        ids = a[pos:pos + n_ids].tolist()
        pos += n_ids
        units = [name_of(u) for u in a[pos:pos + n_units].tolist()]
        pos += n_units
        defs = [[int(a[pos + 2 * k]), name_of(int(a[pos + 2 * k + 1]))] for k in range(n_defs)]
        pos += 2 * n_defs
        uses = [[int(a[pos + 2 * k]), name_of(int(a[pos + 2 * k + 1]))] for k in range(n_uses)]
        pos += 2 * n_uses
        occs = []
        for _ in range(n_occs):
            j, _k, _b, rno, rnl = a[pos:pos + 5]
            pos += 5
            occs.append([int(j), s[rno:rno + rnl]])
        web = {"ids": ids, "units": units, "defs": defs, "uses": uses, "occs": occs}
    cls_name = _CODE_CLASS[int(cls_code)]
    targets = ["%s%d" % (cls_name, int(tb)) for tb in a[pos:pos + n_targets]]
    pos += n_targets

    delta = int(delta_u) if int(delta_u) < (1 << 63) else int(delta_u) - (1 << 64)
    res = {
        "inst": inst_idx,
        "reg": reg,
        "mode": ka.mode,
        "assume_unknown_noncontrol": ka.assume_unknown_noncontrol,
        "refused": bool(refused),
        "reasons": reasons,
        "web": web,
        "targets": targets,
        "chosen": ("%s%d" % (cls_name, int(chosen_base))) if has_chosen else None,
        "rewrites": [],
        "closed_loop_verified": False,
    }
    if unk_risk:
        res["unknown_roots"] = ka.program.unknown_control_roots
    if has_web and not refused:
        res["align"] = int(align)
    elif has_web and reasons and reasons[0] in ("target_not_eligible", "no_free_targets"):
        res["align"] = int(align)

    # Parse rewrites (and advance pos even if refused)
    rw_specs = []
    for _ in range(n_rewrites):
        j, n_pairs = int(a[pos]), int(a[pos + 1])
        pos += 2
        mapping = {}
        for _ in range(n_pairs):
            oo, ol, no, nl, nru, nwu = a[pos:pos + 6]
            pos += 6
            pos += nru + nwu
            mapping[s[oo:oo + ol]] = s[no:no + nl]
        rw_specs.append((j, mapping))

    if refused:
        return res, pos

    rewrites = []
    p_texts = ka.program.texts
    for j, mapping in rw_specs:
        old = p_texts[j]
        new = _sub_multi(old, mapping)
        if not ka._closed_loop_ok(j, mapping, delta, new):
            res["refused"] = True
            res["reasons"] = ["closed_loop_failed"]
            res["chosen"], res["rewrites"] = None, []
            return res, pos
        rewrites.append([j, old, new])
    res["rewrites"] = rewrites
    res["closed_loop_verified"] = True
    return res, pos


def rename_query(lib, ka, inst_idx, reg, to=None, use_batch=False, exclude_webs=frozenset()):
    """rename._rename_query_py's answer."""
    if use_batch and exclude_webs:
        raise Raises(ValueError("exclude_webs is reference-path only"))
    from rsi_core.arches import ur_max_index
    from regflow.program import CLASS_SIZE
    h = _ensure_ka_kernel(lib, ka)
    reg_b = _text(reg)
    to_b = _text(to) if to is not None else b""
    str_b = reg_b + to_b
    excl = sorted(int(k) for k in exclude_webs)
    max_r = min(ka.budget["max_index"], CLASS_SIZE["R"] - 1)
    ur_max = ur_max_index(ka.program.arch)
    # an index outside u64 (negative or past 2**64) is out of range, never wrapped onto another row
    inst_u64 = inst_idx if 0 <= inst_idx < 1 << 64 else 0xFFFFFFFFFFFFFFFF
    arr = _words([
        inst_u64, 0, len(reg_b), 1 if to is not None else 0, len(reg_b), len(to_b),
        1 if use_batch else 0, 1 if ka.mode == "simple" else 0,
        max_r & 0xFFFFFFFFFFFFFFFF, ur_max & 0xFFFFFFFFFFFFFFFF,
        1 if ka.assume_unknown_noncontrol else 0,
        1 if ka.program.unknown_control_roots else 0,
        1 if ka.liveness.unresolved else 0,
        1 if ka.liveness.callret_qualifies else 0,
    ])
    _bits(arr, (ka.liveness.callret_F,))
    arr.append(len(excl))
    arr.extend(_words(excl))

    def read(_code, a, raw):
        res, _ = _decode_rename_item(a, raw.decode(), 0, ka, inst_idx, reg)
        return res

    return _ffi(lib, "regflow_kernel_rename_query", None, read, h.ptr, *_u64_ptr(arr), str_b, len(str_b))


def renames_all_prep(lib, ka, use_batch=True):
    """rename._renames_all_py's answer (one FFI call for the full batch)."""
    from rsi_core.arches import ur_max_index
    from regflow.program import CLASS_SIZE
    h = _ensure_ka_kernel(lib, ka)
    max_r = min(ka.budget["max_index"], CLASS_SIZE["R"] - 1)
    ur_max = ur_max_index(ka.program.arch)
    arr = _words([
        1 if ka.mode == "simple" else 0,
        max_r & 0xFFFFFFFFFFFFFFFF, ur_max & 0xFFFFFFFFFFFFFFFF,
        1 if ka.assume_unknown_noncontrol else 0,
        1 if ka.program.unknown_control_roots else 0,
        1 if ka.liveness.unresolved else 0,
        1 if ka.liveness.callret_qualifies else 0,
    ])
    _bits(arr, (ka.liveness.callret_F,))

    def read(_code, a, raw):
        s = raw.decode()
        cnt = int(a[0])
        pos = 1
        out = []
        flag = ka.assume_unknown_noncontrol
        mode_s = ka.mode
        for _ in range(cnt):
            kind = int(a[pos])
            if kind == 0:
                idx, is_bar = int(a[pos + 1]), bool(a[pos + 2])
                pos += 3
                out.append({
                    "inst": idx, "reg": None, "mode": mode_s,
                    "assume_unknown_noncontrol": flag, "refused": True,
                    "reasons": ["barrier_instruction" if is_bar else "opaque_instruction"],
                    "web": None, "targets": [], "chosen": None,
                    "rewrites": [], "closed_loop_verified": False,
                })
            else:
                idx, ro, rl = int(a[pos + 1]), int(a[pos + 2]), int(a[pos + 3])
                pos += 4
                rn = s[ro:ro + rl]
                item, pos = _decode_rename_item(a, s, pos, ka, idx, rn)
                out.append(item)
        return out

    return _ffi(lib, "regflow_kernel_renames_all_prep", None, read, h.ptr, *_u64_ptr(arr))


def _ensure_mobility(lib, h, ma):
    key = (id(ma), ma._relax, id(ma.mem_cls), id(ma.fence))
    if h.mob_key == key:
        return
    from regflow import memdeps
    relax_bit = 1 if memdeps.RELAX_LOAD_OVER_STORE in ma._relax else 0
    arr = _words([
        relax_bit,
        *(_MEM_CLS_TO_CODE[c] for c in ma.mem_cls),
        *(1 if f else 0 for f in ma.fence),
    ])
    _ffi(lib, "regflow_kernel_set_mobility", None, lambda _c, _a, _t: None, h.ptr, *_u64_ptr(arr))
    h.mob_key = key


def mobility_scan(lib, ma, i, regime, direction):
    """mobility._mobility_scan_py's answer."""
    from regflow.program import name_of
    h = _ensure_ka_kernel(lib, ma.ka)
    _ensure_mobility(lib, h, ma)

    def read(_code, a, _txt):
        kind = int(a[0])
        slots = int(a[1])
        if kind == 0:
            return 0, {"kind": "self_fence", "root": ma.p.insts[i].root}
        if kind == 1:
            j = int(a[2])
            return slots, {"inst": j, "kind": "fence", "root": ma.p.insts[j].root, "text": ma.p.texts[j]}
        if kind == 2:
            j, ek, unit, opq, moved_mc, blocker_mc = map(int, a[2:8])
            ek_s = _MOB_EDGE_KINDS[ek]
            rec = {"inst": j, "kind": ek_s, "text": ma.p.texts[j]}
            if ek_s == "mem":
                rec["mem"] = {"moved": _CODE_TO_MEM_CLS[moved_mc], "blocker": _CODE_TO_MEM_CLS[blocker_mc]}
            else:
                rec["reg"] = name_of(unit)
                if opq:
                    rec["opaque"] = True
            return slots, rec
        b = int(a[2])
        return slots, {"kind": "block_boundary", "block": b}

    return _ffi(
        lib, "regflow_kernel_mobility_scan", None, read,
        h.ptr, i, regime, 1 if direction == "up" else 0,
    )


def mobility_discharge(lib, ma, i, direction, k_steps, dropped):
    """mobility._discharge_py's answer using in-place permutation in Rust."""
    from rsi_core.arches import ur_max_index
    from regflow.mobility import _Discharge, _discharge_py
    from regflow.program import CLASS_SIZE, name_of
    from regflow.rename import _sub_multi
    h = _ensure_ka_kernel(lib, ma.ka)
    _ensure_mobility(lib, h, ma)
    ka = ma.ka
    p = ma.p
    max_r = min(ka.budget["max_index"], CLASS_SIZE["R"] - 1)
    ur_max = ur_max_index(p.arch)
    up = direction == "up"
    arr = _words([
        i, 1 if up else 0, k_steps,
        1 if ka.mode == "simple" else 0,
        max_r & 0xFFFFFFFFFFFFFFFF, ur_max & 0xFFFFFFFFFFFFFFFF,
        1 if ka.assume_unknown_noncontrol else 0,
        1 if p.unknown_control_roots else 0,
        1 if ka.liveness.unresolved else 0,
        1 if ka.liveness.callret_qualifies else 0,
    ])
    _bits(arr, (ka.liveness.callret_F,))

    def read(_code, a, raw):
        status = int(a[0])
        s = raw.decode()
        if status == 1:
            j, ek, unit, n_why = map(int, a[1:5])
            whys = [s[int(a[5 + 2 * x]):int(a[5 + 2 * x]) + int(a[6 + 2 * x])] for x in range(n_why)]
            return False, None, {
                "inst": j, "kind": _MOB_EDGE_KINDS[ek], "reg": name_of(unit),
                "text": p.texts[j], "undischarged": True, "why": whys,
            }
        if status == 2:
            n_why = int(a[1])
            whys = [s[int(a[2 + 2 * x]):int(a[2 + 2 * x]) + int(a[3 + 2 * x])] for x in range(n_why)]
            return False, None, {"kind": "discharge_failed", "why": sorted(set(whys))}

        n_chosen, n_per_inst, n_checks = map(int, a[1:4])
        pos = 4
        renames_report = []
        for _ in range(n_chosen):
            inst = int(a[pos])
            rno, rnl, tno, tnl, n_wids = map(int, a[pos + 1:pos + 6])
            pos += 6
            wids = a[pos:pos + n_wids].tolist()
            pos += n_wids
            n_edges = int(a[pos])
            pos += 1
            edges = []
            for _ in range(n_edges):
                ej, ek, eu = map(int, a[pos:pos + 3])
                pos += 3
                edges.append({"inst": ej, "kind": _MOB_EDGE_KINDS[ek], "reg": name_of(eu)})
            renames_report.append({
                "anchor": [inst, s[rno:rno + rnl]],
                "web": wids,
                "target": s[tno:tno + tnl],
                "discharges": edges,
            })

        def parse_rw_specs(cnt):
            nonlocal pos
            specs = []
            for _ in range(cnt):
                jj, n_pairs = int(a[pos]), int(a[pos + 1])
                pos += 2
                mapping = {}
                delta_units = {}
                for _ in range(n_pairs):
                    oo, ol, no, nl, nru, nwu = map(int, a[pos:pos + 6])
                    pos += 6
                    ru = a[pos:pos + nru].tolist()
                    pos += nru
                    wu = a[pos:pos + nwu].tolist()
                    pos += nwu
                    old_rn = s[oo:oo + ol]
                    new_rn = s[no:no + nl]
                    mapping[old_rn] = new_rn
                    delta_units[old_rn] = (ru, wu, int(new_rn[len(new_rn.rstrip("0123456789")):]) - int(old_rn[len(old_rn.rstrip("0123456789")):]))
                specs.append((jj, mapping, delta_units))
            return specs

        comp_specs = parse_rw_specs(n_per_inst)
        chk_specs = parse_rw_specs(n_checks)

        # Verify closed_loop_ok on candidate deltas[0] (fall back to Python if exotic sass_rw rejects).
        import sass_rw
        seen_chk = set()
        for jj, mapping, du in chk_specs:
            key = (jj, tuple(sorted(mapping.items())))
            if key in seen_chk:
                continue
            seen_chk.add(key)
            new_t = _sub_multi(p.texts[jj], mapping)
            inst_obj = p.insts[jj]
            exp_r = {name_of(u) for u in range(524) if (inst_obj.reads >> u) & 1}
            exp_w = {name_of(u) for u in range(524) if (inst_obj.writes >> u) & 1}
            add_r, add_w = set(), set()
            for rn, (ru, wu, d) in du.items():
                for u in ru:
                    exp_r.discard(name_of(u))
                    add_r.add(name_of(u + d))
                for u in wu:
                    exp_w.discard(name_of(u))
                    add_w.add(name_of(u + d))
            exp_r |= add_r
            exp_w |= add_w
            try:
                rw = sass_rw.classify(new_t)
                ok = set(rw.reads) == exp_r and set(rw.writes) == exp_w
            except Exception:
                ok = False
            if not ok:
                return _discharge_py(ma, i, direction, k_steps, dropped)

        # Compose & verify final lines.
        rewrites = []
        for jj, mapping, du in comp_specs:
            old_t = p.texts[jj]
            new_t = _sub_multi(old_t, mapping)
            inst_obj = p.insts[jj]
            exp_r = {name_of(u) for u in range(524) if (inst_obj.reads >> u) & 1}
            exp_w = {name_of(u) for u in range(524) if (inst_obj.writes >> u) & 1}
            add_r, add_w = set(), set()
            for rn, (ru, wu, d) in du.items():
                for u in ru:
                    exp_r.discard(name_of(u))
                    add_r.add(name_of(u + d))
                for u in wu:
                    exp_w.discard(name_of(u))
                    add_w.add(name_of(u + d))
            exp_r |= add_r
            exp_w |= add_w
            try:
                rw = sass_rw.classify(new_t)
                ok = set(rw.reads) == exp_r and set(rw.writes) == exp_w
            except Exception:
                ok = False
            if not ok:
                return False, None, {"kind": "discharge_failed", "why": ["closed_loop_failed:%d" % jj]}
            rewrites.append([jj, old_t, new_t])

        # Incremental rescan on rewritten rows only.
        crossed = [i - t if up else i + t for t in range(1, k_steps + 1)]
        dis = _Discharge(ma, ka, None, crossed + [i])
        renamed = dis.rescan(rewrites)
        for j in crossed:
            a_i, b_i = (j, i) if up else (i, j)
            kinds = renamed._blocking(a_i, b_i, 1)
            if kinds:
                record = renamed._edge_record(j, i, kinds)
                record["undischarged"] = True
                record["why"] = ["renamed_scan_still_blocked"]
                return False, None, record
        return True, {"renames": renames_report, "rewrites": rewrites, "closed_loop_verified": True}, None

    return _ffi(lib, "regflow_kernel_discharge_prep", None, read, h.ptr, *_u64_ptr(arr))


def solve_groups(lib, ka, groups):
    """pairs._solve_groups_py's answer."""
    flat_members = []
    str_chunks = []
    str_off = 0

    def push_str(s):
        nonlocal str_off
        b = _text(s)
        off = str_off
        str_chunks.append(b)
        str_off += len(b)
        return off, len(b)

    total_m = sum(len(g["members"]) for g in groups)
    arr_list = [len(groups), total_m]
    for g in groups:
        lo, ll = push_str(g["label"])
        align = int(g["align"])
        if align <= 0:
            raise Refused("bound: non-positive alignment")
        arr_list.extend((lo, ll, align, len(g["members"])))
        for m in g["members"]:
            flat_members.append(m)
            mlo, mll = push_str(m.label)
            ro, rl = push_str(",".join(m.query["reasons"]))
            opts = sorted(m.opts)
            reg = sorted(m.region | m.ext_region)
            wids = list(m.web_ids)
            if any(x < 0 for x in opts) or any(x < 0 for x in reg) or any(x < 0 for x in wids):
                raise Refused("bound: negative index in solve_groups")
            arr_list.extend((
                mlo, mll, _CLASS_CODE[m.cls], m.cur, m.width, 1 if m.pinned else 0,
                ro, rl, len(opts), len(reg), len(wids),
            ))
            # masks packed separately via _bits
            arr_list.extend(int.from_bytes(x.to_bytes(8 * W524, "little")[8 * k:8 * k + 8], "little")
                            for x in (m.units_mask, m.ext_forbidden) for k in range(W524))
            arr_list.extend(opts)
            arr_list.extend(reg)
            arr_list.extend(wids)

    arr = _words(arr_list)
    str_b = b"".join(str_chunks)

    def read(_code, a, raw):
        status = int(a[0])
        s = raw.decode()
        if status == 2:
            do, dl = int(a[1]), int(a[2])
            return {"solved": False, "reasons": ["webs_welded"], "detail": s[do:do + dl]}
        if status == 3:
            do, dl = int(a[1]), int(a[2])
            return {"solved": False, "reasons": ["mixed_class"], "detail": s[do:do + dl]}
        if status == 0:
            ng, nm = int(a[1]), int(a[2])
            bases_raw = a[3:3 + ng].tolist()
            places_raw = a[3 + ng:3 + ng + nm].tolist()
            bases, moves, placements = {}, [], {}
            mi = 0
            for gi, g in enumerate(groups):
                cls = g["members"][0].cls
                bases[g["label"]] = "%s%d" % (cls, bases_raw[gi])
                for m in g["members"]:
                    t = places_raw[mi]
                    placements[m.label] = "%s%d" % (m.cls, t)
                    if t != m.cur:
                        moves.append((m, "%s%d" % (m.cls, t)))
                    mi += 1
            return {"solved": True, "bases": bases, "moves": moves, "placements": placements}
        # status == 1: no_free_window
        dgi, cand_cnt = int(a[1]), int(a[2])
        pos = 3
        refusals = {}
        for _ in range(cand_cnt):
            ko, kl, nv = int(a[pos]), int(a[pos + 1]), int(a[pos + 2])
            pos += 3
            vals = []
            for _ in range(nv):
                vo, vl = int(a[pos]), int(a[pos + 1])
                pos += 2
                vals.append(s[vo:vo + vl])
            refusals[s[ko:ko + kl]] = vals
        bg = groups[dgi]
        return {
            "solved": False,
            "reasons": ["no_free_window"],
            "blocking_group": bg["label"],
            "blocking_members": [
                {"label": m.label, "pinned": m.pinned, "reasons": list(m.query["reasons"])}
                for m in bg["members"]
            ],
            "candidate_refusals": refusals,
        }

    return _ffi(lib, "regflow_solve_groups", None, read, *_u64_ptr(arr), str_b, len(str_b))


def reaching_edges(lib, program, cfg):
    """depcheck._reaching_edges_py's answer."""
    n = program.n
    if n == 0:
        return frozenset()
    nb = len(cfg.blocks)
    if len(cfg.rpo) != nb or not _blocks_partition(cfg.blocks, n):
        raise Refused("bound: the blocks or the RPO do not cover the function once, in order")

    def read(_code, a, _txt):
        cnt = int(a[0])
        u64_max = (1 << 64) - 1
        return frozenset(
            (int(a[1 + 4 * k]), int(a[2 + 4 * k]),
             -1 if int(a[3 + 4 * k]) == u64_max else int(a[3 + 4 * k]),
             int(a[2 + 4 * k]),
             "merge" if a[4 + 4 * k] else "use")
            for k in range(cnt)
        )

    h = _kernel_for(program, cfg) if _is_real_program(program) else None
    if h is not None:
        return _ffi(lib, "regflow_kernel_reaching_edges", None, read, h.ptr)

    insts = program.insts
    entries = set(cfg.entries)
    arr = _words([n, nb, *(x for se in cfg.blocks for x in se), *cfg.rpo,
                  *(1 if b in entries else 0 for b in range(nb)),
                  *_edges(cfg.pred, nb)])
    _distinct(arr, ([x.reads for x in insts], [x.writes for x in insts], [x.kill for x in insts]))
    return _ffi(lib, "regflow_reaching_edges", arr, read)


_PASSES = {
    "parse_plr": parse_plr,
    "parse_hex": parse_hex,
    "compare_function": compare_function,
    "webs": webs,
    "backward": backward,
    "check_structural": check_structural,
    "cfg_rederive": cfg_rederive,
    "batch_masks": batch_masks,
    "rename_query": rename_query,
    "renames_all_prep": renames_all_prep,
    "mobility_scan": mobility_scan,
    "mobility_discharge": mobility_discharge,
    "solve_groups": solve_groups,
    "reaching_edges": reaching_edges,
}


# -- LEGACY: the shadow comparison ---------------------------------------------------------

SINKS = {"compare_function": 3}


def _shadow(m, site, python, args):
    at = SINKS.get(site)
    nat_args = args if at is None else args[:at] + (type(args[at])(),) + args[at + 1:]
    nat_from = None if at is None else _sink_state(nat_args[at])
    nat, why = answer(site, *nat_args)
    if nat is PYTHON:
        with _FALLBACK_LOCK:
            _FALLBACKS[site] += 1
    else:
        stats().note(m, site, why)
    py_from = None if at is None else _sink_state(args[at])
    try:
        py = python(*args)
    except Exception as e:  # noqa: BLE001
        py = e
    if why is None and nat is not PYTHON:
        got_py, got_nat = _canon(site, py), _canon(site, nat)
        if at is not None:
            got_py = (got_py, _added(args[at], py_from))
            got_nat = (got_nat, _added(nat_args[at], nat_from))
        if got_py != got_nat:
            report_mismatch(m, site, py, nat, args)
    if isinstance(py, Exception):
        raise py
    return py


def _sink_state(sink):
    return [(s, len(v) if type(v) is list else v) for s in type(sink).__slots__
            for v in (getattr(sink, s),)]


def _added(sink, state):
    return tuple((s, _plain(getattr(sink, s)[was:]) if type(getattr(sink, s)) is list
                  else getattr(sink, s) - was) for s, was in state)


def _canon(site, x):
    if site == "webs" and not isinstance(x, Exception):
        from regflow.liveness import WebLiveRows, WebLiveView
        ws, def_web, use_web, barrier_reach, poison_reach, wli, wlo = x
        live = wli.live if isinstance(wli, WebLiveView) else WebLiveRows(wli, wlo)
        return (_plain(ws), ("mapping", frozenset(_plain(item) for item in def_web.items())),
                _plain(use_web), _plain([barrier_reach, poison_reach, list(wli), list(wlo)]),
                ("runs", tuple(sorted(live.runs()))))
    return _plain(x)


def _web_live_answers(webs, web_live_in, web_live_out):
    """Every question the web liveness answers, over every row and web: WebLiveFlips' in a native webs
    answer, WebLiveRows' in a Python one. The tests compare both with it; shadow mode does not, because it
    asks rows times webs questions."""
    from regflow.liveness import WebLiveRows, WebLiveView
    live = (web_live_in.live if isinstance(web_live_in, WebLiveView)
            else WebLiveRows(web_live_in, web_live_out))
    rows, ws = range(len(web_live_in)), range(len(webs))
    return ([(bool(live.live_in(r, k)), bool(live.live_out(r, k))) for r in rows for k in ws],
            sorted(live.rows_live_in(ws)), sorted(live.runs()))


def _plain(x):
    t = type(x)
    if t is int or t is str:
        return x
    if t is list or t is tuple:
        return (t.__name__, tuple(_plain(y) for y in x))
    if t is dict:
        return ("dict", tuple((_plain(k), _plain(v)) for k, v in x.items()))
    if t is set or t is frozenset:
        return (t.__name__, frozenset(_plain(y) for y in x))
    if isinstance(x, Exception):
        return ("raises", t.__name__, _plain(x.args))
    slots = getattr(t, "__slots__", None)
    if slots and t.__module__.startswith("regflow"):
        return (t.__name__, tuple((s, _plain(getattr(x, s, None))) for s in slots))
    return (t.__name__, x)


def report_mismatch(mode_, site, py, nat, inputs):
    path = save_repro(site, inputs, py, nat)
    msg = "regflow shadow: native differs from Python in %s; inputs and answers: %s" % (site, path)
    print(msg, file=sys.stderr)
    if mode_ == "shadow-strict":
        raise AssertionError("regflow shadow-strict: " + msg[len("regflow shadow: "):])


def save_repro(site, inputs, py, nat):
    global _REPROS
    import pickle
    with _LOCK:
        if _REPROS >= MAX_REPROS:
            return None
        _REPROS += 1
    try:
        fd, p = tempfile.mkstemp(prefix="regflow_%s_mismatch_" % site, suffix=".pkl")
    except OSError:
        return None
    rec = {"site": site, "inputs": inputs, "python": py, "native": nat}
    try:
        with os.fdopen(fd, "wb") as f:
            try:
                blob = pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:  # noqa: BLE001
                blob = pickle.dumps({k: repr(v) for k, v in rec.items()})
            f.write(blob)
    except OSError:
        return None
    return p


def _main(argv=None):
    """--stamp prints the stamp this tree asks for; --write writes it to the crate's REF_SHA."""
    argv = sys.argv[1:] if argv is None else argv
    sha = ref_sha()
    if sha is None:
        print("regflow_native: a ported object's source is unreadable", file=sys.stderr)
        return 1
    if "--write" in argv:
        stale = changed()
        if stale:
            print("regflow_native: update BAKED or READS (and the Rust) first: %s" % ", ".join(stale),
                  file=sys.stderr)
            return 1
        p = CRATE / "REF_SHA"
        p.write_text(sha + "\n")
        print("wrote %s: %s" % (p, sha))
    else:
        print(sha)
    return 0


if __name__ == "__main__":
    _here = Path(__file__).resolve()
    for _p in (_here.parents[4] / "core", _here.parents[2], _here.parents[1]):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from regflow import regflow_native as _self
    sys.exit(_self._main(sys.argv[1:]))

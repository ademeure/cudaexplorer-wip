"""Loader, stamp verifier, and shadow comparator for libtiming (sass-isa/native/timing).

Pure Python stdlib at import; ctypes is imported lazily only when TIMING_NATIVE != "0".
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import operator
import os
import sys
import textwrap
import threading
from pathlib import Path

MODES = ("0", "1", "auto", "shadow", "shadow-strict")
ABI = 1
CRATE = Path(__file__).resolve().parents[1] / "native" / "timing"
FIX = "run `make timing-native`, or set TIMING_NATIVE=0 for Python"

#: Reference Python functions in resolve.py whose canonical ASTs are covered by REF_SHA.
PORTED_RESOLVE = (
    "_resolve_py",
    "_resolve_uncached",
    "_resolve_own",
    "_merge_identical",
    "_copies_an_assumed_pipe",
    "_take_latencies",
    "_adopt",
    "_raw_ready_py",
    "raw_ready_of",
    "_ready_fixed",
    "_ready_pred",
    "_ready_upred",
    "_pair_readiness_py",
    "pair_readiness_of",
    "_pair_candidates",
    "_dmma_candidate",
    "_umov_candidate",
    "_mma_in_candidate",
    "_operand_roles",
    "dest_offset",
    "src_roles",
    "_scan_kv",
    "_scan_pol",
    "_catalog_entry_by_mods",
    "catalog_entry",
    "pipe_label_field",
    "_guard_read_py",
    "_pred_result_py",
    "_upred_result_py",
    "_mma_in_py",
    "_load_level_py",
    "_load_busy_py",
)

#: Semantic constants in resolve.py baked into Rust as literals.
BAKED = {
    "SCHEMA": "sass-isa/timing_law@1",
    "IDENTICAL_SCHEMA": "sass-isa/timing-identical@1",
    "UNITS": (
        "fmaheavy", "fma", "alu", "uniform", "xu", "fp64", "tensor", "lsu",
        "adu", "cbu", "tex", "misc", "control",
    ),
    "NO_PIPE_UNITS": frozenset({"control"}),
    "FIXED_UNITS": frozenset({"fmaheavy", "fma", "alu", "uniform"}),
    "MMA_ROOTS": frozenset({"HMMA", "IMMA", "QMMA", "OMMA", "BMMA"}),
    "PRED_ROOTS": frozenset({"ISETP", "FSETP", "HSETP2", "PLOP3", "R2P"}),
    "UPRED_ROOTS": frozenset({"UISETP", "UFSETP", "UPLOP3", "UR2UP", "VOTEU"}),
    "_WIDE": frozenset({"64", "U64", "S64"}),
    "CONVERT_ROOTS": frozenset({"F2F", "F2I", "I2F", "FRND", "I2I", "F2IP", "I2FP", "F2FP"}),
    "TYPE_MODS": frozenset({
        "F16", "BF16", "F32", "F64", "TF32", "E4M3", "E5M2", "E2M1", "E3M2",
        "E2M3", "UE8M0", "S8", "U8", "S16", "U16", "S32", "U32", "S64", "U64",
    }),
    "ATOMIC_ROOTS": frozenset({"ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS"}),
    "ATOMIC_OPS": frozenset({
        "ADD", "EXCH", "MIN", "MAX", "AND", "OR", "XOR", "INC", "DEC", "CAS", "CAST",
        "SAFEADD", "POPC", "ARRIVE",
    }),
    "_ATOMIC_TYPES": frozenset({
        "F16", "BF16", "F32", "F64", "TF32", "E4M3", "E5M2", "E2M1", "E3M2",
        "E2M3", "UE8M0", "S8", "U8", "S16", "U16", "S32", "U32", "S64", "U64",
        "F16x2", "BF16x2", "F16X2", "BF16X2",
    }),
    "POLICY_MODS": frozenset({
        "STRONG", "GPU", "SYS", "NA", "EL", "EF", "EU", "LU", "MMIO", "BYPASS",
        "ZFILL", "CONSTANT", "LTC64B", "LTC128B", "LTC256B", "PRIVATE",
    }),
    "SIG_MODS": frozenset({"256", "ENL2", "CAS", "CAST", "SPIN", "64", "128", "F64", "U64", "S64"}),
    "HARMLESS_MODS": frozenset({
        "E", "LUT", "FTZ", "RN", "RZ", "RM", "RP", "SAT", "NTZ", "AND", "OR", "XOR",
        "EX", "GT", "GE", "LT", "LE", "EQ", "NE", "GTU", "GEU", "LTU", "LEU", "EQU",
        "NEU", "NUM", "NAN", "U32", "S32", "U16", "S16",
    }),
    "NO_DEST_ROOTS": frozenset({
        "WARPSYNC", "BRX", "BRXU", "JMX", "JMP", "RET", "CALL", "BAR", "BRA",
        "EXIT", "KILL", "BREAK", "BSYNC", "BSSY", "NANOSLEEP", "YIELD",
        "ST", "STG", "STS", "STL", "RED", "REDG", "CCTL", "MEMBAR", "DEPBAR", "NOP",
    }),
    "_PLACEHOLDER": frozenset({"RZ", "URZ", "PT", "UPT"}),
    "_CARRY_ROOTS": frozenset({"IADD3", "IADD", "LEA", "IMAD", "UIADD3", "ULEA", "UIMAD", "VOTE", "VOTEU"}),
    "_ROLE_UNIT_MAX": 7,
    "PAIR_TABLES": ("lsu_pairs", "half_pairs", "class_b_pairs"),
    "_ST_RANK": {"CONFIRMED": 3, "measured": 2, "inferred": 1},
    "RATE_FIELDS": ("units", "pipe", "mode", "busy", "cadence", "slots", "peak", "stall_extra", "steer"),
    "RATE_META": (
        "rule", "rule_index", "subpipe", "steered_class_b", "holds_unit",
        "timing_units", "timing_holds",
    ),
    "LATENCY_FIELDS": (
        "raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
        "pred_data", "pred_guard", "release", "read_release", "bar_release",
    ),
    "MEASURED": frozenset({"CONFIRMED", "measured"}),
    "_OWN_EXACT_FIELDS": (
        "raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
        "pred_data", "pred_guard",
    ),
    "_ADOPT_RANK": {
        "CONFIRMED": 6, "measured": 5, "inferred": 4, "inherited": 3, "assumed": 2, "nvidia": 1,
    },
    "_SPACINGS": frozenset({
        "raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
        "pred_data", "pred_guard",
    }),
    "_SALIENT": (
        "WIDE", "HI", "X", "64", "128", "F64", "S64", "U64", "F16", "BF16", "F32",
        "E8M0", "E4M3", "E5M2", "S8", "U8", "MMA", "E8",
    ),
    "LOAD_ROOTS": frozenset({"LDG", "LD"}),
    "LEVELS": ("L1", "L2", "DRAM"),
    "_LOAD_WIDTH": (("256", 32), ("128", 16), ("64", 8), ("U16", 2), ("S16", 2), ("U8", 1), ("S8", 1)),
    "_UP_READ": {"BRA": "bra", "UISETP": "chain", "UPLOP3": "chain"},
    "_FIXED_READ_UNITS": frozenset({"alu", "fma", "fmaheavy", "uniform"}),
    "CONTRACT_KEYS": frozenset({"contract", "_contract"}),
    "ANSWER_CONTRACT_KEYS": frozenset({"contract", "contract_source"}),
    "_CONTRACT_SECTIONS": (
        ("units", "tensor"), ("units", "uniform"), ("units", "xu"), ("forward",),
        ("predicate",), ("upredicate",), ("fixed_overrides",), ("issue",),
    ),
}


class Unusable(RuntimeError):
    """libtiming is missing, stale, patched, or TIMING_NATIVE is invalid."""


try:
    from rsi_core import forksafe as _forksafe
except ImportError:     # loaded alone where rsi_core is not importable, as resolve.py may be: plain locks, and
    _forksafe = None    # libtiming does not load (_load_unlocked), so timing stays on Python

_LOCK = _forksafe.fresh(threading.Lock()) if _forksafe else threading.Lock()

#: Held across every libtiming call and taken by every fork (rsi_core.forksafe.held). libtiming keeps its store
#: behind one Rust mutex, and a fork while another thread held it would leave the child's copy locked for good,
#: so a fork waits for the call in flight. Reentrant, because a native route may ask resolve.py for a value
#: (law_sha) on the way.
CALL_LOCK = _forksafe.held(threading.RLock()) if _forksafe else threading.RLock()

_LOADED = {}
_OPENED = {}
_EXT = "dylib" if sys.platform == "darwin" else "so"
_DEFAULT_LIB_PATH = CRATE / "target" / "release" / f"libtiming.{_EXT}"
_DEFAULT_LIB_STR = str(_DEFAULT_LIB_PATH)
_BAKED_ITEMS = tuple(BAKED.items())
_BAKED_GETTER = operator.itemgetter(*tuple(BAKED.keys()))
_BAKED_CACHE = {}


def mode() -> str:
    """Return TIMING_NATIVE mode ('0', '1', 'auto', 'shadow', 'shadow-strict')."""
    v = (os.environ.get("TIMING_NATIVE") or "").strip().lower()
    if not v:
        return "auto"
    if v not in MODES:
        raise Unusable(f"TIMING_NATIVE={v!r}: expected unset or one of {', '.join(MODES)}")
    return v


def _lib_path_fast() -> tuple:
    override = os.environ.get("TIMING_NATIVE_LIB")
    if override:
        ov = override.strip()
        if ov:
            return ov, ov
    return _DEFAULT_LIB_STR, ""


def _lib_path() -> tuple:
    path_str, override = _lib_path_fast()
    return Path(path_str), override


def _sources(folder: Path, rel: str, above: tuple, files: dict) -> None:
    real = os.path.realpath(folder)
    if real in above:
        return
    for name in os.listdir(folder):
        p = folder / name
        if p.is_dir():
            _sources(p, f"{rel}/{name}", (*above, real), files)
        elif name.endswith(".rs") and p.is_file():
            files[f"{rel}/{name}".encode("utf-8")] = p


def src_hash(crate: Path = CRATE) -> "str | None":
    src_dir = crate / "src"
    if not src_dir.is_dir():
        return None
    files = {}
    _sources(src_dir, "src", (), files)
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel].read_bytes()
        h.update(rel + b"\0" + len(data).to_bytes(8, "little") + data + b"\0")
    return h.hexdigest()


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_docstring(stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _canon(node) -> str:
    if isinstance(node, list):
        return "[%s]" % ",".join(_canon(x) for x in node)
    if not isinstance(node, ast.AST):
        return repr(node)
    out = []
    for k in node._fields:
        v = getattr(node, k, None)
        if k == "body" and isinstance(node, _DEFS) and v and _is_docstring(v[0]):
            v = v[1:]
        if v is None or (isinstance(v, list) and not v):
            continue
        out.append(f"{k}={_canon(v)}")
    return f"{type(node).__name__}({','.join(out)})"


def _canon_source(obj) -> str:
    return _canon(ast.parse(textwrap.dedent(inspect.getsource(obj))))


def _canon_val(v) -> str:
    if isinstance(v, frozenset):
        return f"frozenset({sorted(_canon_val(x) for x in v)!r})"
    if isinstance(v, dict):
        return "{%s}" % ",".join(f"{k!r}:{_canon_val(val)}" for k, val in sorted(v.items()))
    if isinstance(v, tuple):
        return "(%s)" % ",".join(_canon_val(x) for x in v)
    return repr(v)


def ref_sha(resolve_mod) -> "str | None":
    """SHA-256 over ported resolve.py functions and BAKED constants, and over the bytes of resolve.py and
    contract.py: the Rust code also mirrors their regexes, form tables and helpers, which no list here names,
    so any edit to either file refuses the library until it is ported and stamped again (auto then runs
    Python)."""
    h = hashlib.sha256()
    for name in ("resolve.py", "contract.py"):
        try:
            data = (Path(__file__).resolve().parent / name).read_bytes()
        except OSError:
            return None
        h.update(f"FILE:{name}:{len(data)}\0".encode("utf-8") + data)
    for k, v in sorted(BAKED.items()):
        h.update(f"BAKED:{k}={_canon_val(v)}\0".encode("utf-8"))
    for name in PORTED_RESOLVE:
        fn = getattr(resolve_mod, name, None)
        if fn is None:
            return None
        try:
            src = _canon_source(fn)
        except (OSError, TypeError, SyntaxError):
            return None
        h.update(name.encode("utf-8") + b"\0" + src.encode("utf-8"))
        h.update(repr((fn.__name__, getattr(fn, "__defaults__", None),
                       getattr(fn, "__kwdefaults__", None))).encode("utf-8"))
    return h.hexdigest()


def changed(resolve_mod) -> list:
    ns = getattr(resolve_mod, "_ns", None)
    if ns is None:
        return [name for name, want in _BAKED_ITEMS if getattr(resolve_mod, name, None) != want]
    return [name for name, want in _BAKED_ITEMS if ns.get(name) != want]


def _fast_baked_ok(resolve_mod) -> bool:
    ns = getattr(resolve_mod, "_ns", None)
    if ns is None:
        return not changed(resolve_mod)
    rid = id(resolve_mod)
    want_tuple = _BAKED_CACHE.get(rid)
    if want_tuple is None:
        if changed(resolve_mod):
            return False
        want_tuple = tuple(
            dict(want) if isinstance(want, dict) else ns[name]
            for name, want in _BAKED_ITEMS
        )
        _BAKED_CACHE[rid] = want_tuple
        return True
    try:
        return _BAKED_GETTER(ns) == want_tuple
    except KeyError:
        return False


def _stat_sig_str(path_str: str):
    try:
        st = os.stat(path_str)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _stat_sig(p: Path):
    return _stat_sig_str(str(p))


def _bind(lib, ctypes):
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u8_pp = ctypes.POINTER(c_u8_p)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_sz = ctypes.c_size_t

    lib._ctypes = ctypes
    lib.timing_abi.restype = ctypes.c_uint32
    lib.timing_abi.argtypes = []
    lib.timing_src_hash.restype = None
    lib.timing_src_hash.argtypes = [ctypes.c_char_p]
    lib.timing_ref_sha.restype = None
    lib.timing_ref_sha.argtypes = [ctypes.c_char_p]
    lib.timing_free.restype = None
    lib.timing_free.argtypes = [c_u8_p, c_sz, c_sz]
    lib.timing_forget.restype = None
    lib.timing_forget.argtypes = [ctypes.c_char_p, c_sz]

    outs = [c_u8_pp, c_sz_p, c_sz_p]
    donor1 = [ctypes.c_void_p, c_sz, c_sz_p]

    lib.timing_resolve_packed.restype = c_i32
    lib.timing_resolve_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, c_i64,
    ] + donor1 + [ctypes.POINTER(c_i64)] + outs     # the identities the answer was read from (17 i64s)

    lib.timing_pair_readiness.restype = c_i32
    lib.timing_pair_readiness.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz,
    ] + donor1 + outs

    lib.timing_raw_ready_packed.restype = c_i32
    lib.timing_raw_ready_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        c_i32,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz,
    ] + donor1 + donor1 + outs

    lib.timing_guard_read_packed.restype = c_i32
    lib.timing_guard_read_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
    ] + donor1 + outs

    lib.timing_pred_result_packed.restype = c_i32
    lib.timing_pred_result_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz,
    ] + donor1 + outs

    lib.timing_upred_result_packed.restype = c_i32
    lib.timing_upred_result_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
    ] + outs

    lib.timing_mma_in_packed.restype = c_i32
    lib.timing_mma_in_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz,
    ] + donor1 + outs

    for fn_name in ("timing_load_level_packed", "timing_load_busy_packed"):
        fn = getattr(lib, fn_name)
        fn.restype = c_i32
        fn.argtypes = [
            ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
            ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, c_i64,
        ] + donor1 + outs

    lib.timing_contract_floors_packed.restype = c_i32
    lib.timing_contract_floors_packed.argtypes = [
        ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz, c_i32, c_i32, ctypes.c_char_p, c_sz,
        ctypes.c_char_p, c_sz,
    ] + outs


def _load_unlocked(path: Path, override: str, resolve_mod):
    if _forksafe is None:
        return None, "rsi_core is not importable, so a fork could copy libtiming's store mutex held"
    if not path.is_file():
        if override:
            return None, f"TIMING_NATIVE_LIB={override!r} does not exist ({FIX})"
        return None, f"no native library at {path} ({FIX})"
    import ctypes
    lib = _OPENED.get(str(path))
    if lib is None:
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as e:
            return None, f"failed to load {path}: {e} ({FIX})"
        _OPENED[str(path)] = lib
    try:
        _bind(lib, ctypes)
        abi = lib.timing_abi()
        if abi != ABI:
            return None, f"{path} has ABI {abi}, expected {ABI} ({FIX})"
        buf = ctypes.create_string_buffer(65)
        lib.timing_src_hash(buf)
        built_src = buf.value.decode("ascii", errors="replace")
        want_src = src_hash(CRATE)
        if want_src is not None and built_src != want_src:
            return None, f"{path} was built from stale Rust sources ({FIX})"
        lib.timing_ref_sha(buf)
        built_ref = buf.value.decode("ascii", errors="replace")
        if resolve_mod is not None:
            want_ref = ref_sha(resolve_mod)
            if want_ref is None:
                return None, "patched: a ported resolve.py function is unreadable"
            if built_ref != want_ref:
                return None, (
                    f"{path} REF_SHA {built_ref[:12]} does not match resolve.py {want_ref[:12]} ({FIX})"
                )
    except Exception as e:  # noqa: BLE001
        return None, f"{path} failed stamp check: {type(e).__name__}: {e} ({FIX})"
    return lib, None


def library(resolve_mod=None):
    """Return (ctypes.CDLL, None) or (None, reason)."""
    path_str, override = _lib_path_fast()
    rid = id(resolve_mod) if resolve_mod is not None else 0
    key = (path_str, _stat_sig_str(path_str), rid)
    got = _LOADED.get(key)
    if got is None:
        with _LOCK:
            got = _LOADED.get(key)
            if got is None:
                got = _load_unlocked(Path(path_str), override, resolve_mod)
                _LOADED[key] = got
    if got[0] is not None and resolve_mod is not None:
        if not _fast_baked_ok(resolve_mod):
            bad = changed(resolve_mod)
            if bad:
                return None, f"patched: BAKED constants changed in resolve.py: {', '.join(bad)}"
    return got


def strict_library(resolve_mod=None):
    """Return ctypes.CDLL or raise Unusable."""
    lib, why = library(resolve_mod)
    if lib is None:
        raise Unusable(why)
    return lib


def values_equal(a, b) -> bool:
    """Strict value + type equality (True != 1, 2.0 != 2), with dict keys equal and in the same order, since a
    caller that walks a dict sees its order."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if list(a) != list(b):
            return False
        return all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    return a == b


def _write_ref_sha() -> int:
    import importlib.util
    res_path = Path(__file__).resolve().parent / "resolve.py"
    spec = importlib.util.spec_from_file_location("_timing_resolve_stamp", str(res_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sha = ref_sha(mod)
    if not sha:
        print("failed to compute REF_SHA from resolve.py", file=sys.stderr)
        return 1
    out_path = CRATE / "REF_SHA"
    out_path.write_text(sha, encoding="ascii")
    print(f"wrote {out_path}: {sha}")
    return 0


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        raise SystemExit(_write_ref_sha())
    print("usage: python3 _timing_native.py --write")
    raise SystemExit(2)

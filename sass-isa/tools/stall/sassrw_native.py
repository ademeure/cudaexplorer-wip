"""Native bridge for libsassrw: compact mmap rw_synth store, classifier, and role mapper.

Modes via SASSRW_NATIVE (default "1"):
  "0"             pure Python only; ctypes is never imported
  "1"             native store, classifier, and roles when libsassrw loads
  "auto"          native when available, else Python fallback
  "shadow"        run both native and Python; log mismatches
  "shadow-strict" run both native and Python; raise AssertionError on any mismatch
With SASSRW_NATIVE unset, verify_barriers' off switch VB_NATIVE_WALK=0 or regflow's REGFLOW_NATIVE=0
makes the mode "0".

SASSRW_NATIVE_LIB sets an explicit library path (Cross-Unit Rule 2) and refuses
loudly with RuntimeError if the file is missing, unreadable, wrong ABI, or stale.

The port copies Python, and runs only while that Python is the Python it copies. The library
loads only when its REF_SHA equals the stamp of the imported Python (PORT: sass_rw's ported
functions and constants, and its two parts whole) and the three modules' files on disk are the
bytes sass_rw's import ran. watch() snapshots, from sass_rw's import, the sass_rw names the port
reads and every name of sass_rw_rules and sass_rw_roles, and gives those modules a class whose
__setattr__ and __delattr__ recompute MODULES_OK when a watched name is written, while
sass_rw_rules.RULES keeps its own ``intact`` flag. Each call reads those two booleans and nothing
else about the Python it copies, so a test that patches a rule or a name and restores it gets the
native path back. Not detected, and accepted (docs/perf/NATIVE_WALKS.md, "Stated limits"): a write
into a module's __dict__ that bypasses setattr, a write into RULES through dict's own methods, a
function whose ``__code__`` or defaults are changed in place (a ported function's after the load,
one inside the two whole modules at any time), and a method replaced on RW.

The module helpers classify() and operand_roles() give (answer, None), or (None, why) when Python
must answer the row: the text is not ASCII, the Rust side hands the row over (status 1, or a
misaligned spec, bit 11), a register name has no id, a guess is not allowed, or the call failed.
STATS counts each reason. native_lib, and so ctypes, is imported only once the library is wanted.

``python3 sassrw_native.py --stamp`` prints the stamp the crate's REF_SHA must hold; ``--write``
writes it.
"""
from __future__ import annotations

import array
import collections.abc
import json
import logging
import os
import struct
import sys
import threading
import types
from pathlib import Path

ABI = 2
MODES = ("0", "1", "auto", "shadow", "shadow-strict")
DEFAULT_MODE = "1"
ENV_MODE = "SASSRW_NATIVE"
ENV_LIB = "SASSRW_NATIVE_LIB"

_CRATE_DIR = Path(__file__).resolve().parents[2] / "native" / "sassrw"
_SRC_DIR = _CRATE_DIR / "src"

_LOG = logging.getLogger("sass_rw.native")
_LOG.addHandler(logging.NullHandler())

try:
    from rsi_core import forksafe as _forksafe
except ImportError:
    _forksafe = None


def _fresh_lock():
    """A lock that a forked child gets free (forksafe.fresh, as native_lib makes its load lock),
    or a plain lock where rsi_core is not importable. It imports no ctypes."""
    lock = threading.Lock()
    return _forksafe.fresh(lock) if _forksafe is not None else lock


_LOAD_LOCK = _fresh_lock()

_LIB_CACHE: dict[tuple[str, int, int], "_NativeLib"] = {}

_TIER_NAMES = ("none", "synth", "learned", "rule", "guess")
_CTX_NAMES = ("G", "A", "X", "P", "D", "?")

_KIND_TABLES = (
    tuple(f"R{i}" for i in range(512)),
    tuple(f"UR{i}" for i in range(128)),
    tuple(f"P{i}" for i in range(16)),
    tuple(f"UP{i}" for i in range(16)),
)
_KIND_PREFIXES = ("R", "UR", "P", "UP")
_REG_TO_ID: dict[str, int] = {
    name: (kind << 24) | num
    for kind, table in enumerate(_KIND_TABLES)
    for num, name in enumerate(table)
}
_ID_TO_REG: dict[int, str] = {v: k for k, v in _REG_TO_ID.items()}

_ENTRY_STRUCT = struct.Struct("<BBHHHI f".replace(" ", ""))


def _flags(word):
    """(status, tier, unknown, barrier, guessed, misaligned) of classify's flags word (lib.rs
    srw_classify_into): tier bits 0-7, unknown bit 8, barrier bit 9, guessed bit 10, a misaligned
    spec bit 11 (with status 0 and tier guess, the key in srw_last_misaligned), status bits 16-23
    (0 answered, 1 Python answers). On status 1 nothing else in the record is meaningful, so only
    the status is read. A tier outside _TIER_NAMES on status 0 reads as status -1, a failed
    call."""
    status, tier = (word >> 16) & 0xFF, word & 0xFF
    if status == 1:
        return (1, None, False, False, False, False)
    if tier >= len(_TIER_NAMES):
        return (-1, None, False, False, False, False)
    return (status, _TIER_NAMES[tier], bool(word >> 8 & 1), bool(word >> 9 & 1),
            bool(word >> 10 & 1), bool(word >> 11 & 1))


#: sass_rw's functions and class the crate copies (classify.rs, parse.rs, roles.rs; RW, whose
#: defaults are Python's answers too; and the artifact reads build_artifact matches, format.rs,
#: whose helpers _expand and _ps_of are nested in _synth_keys): the port stamp hashes their sources
PORTED = ("_classify_py", "_apply_source_forms", "rw_key", "form_key", "operand_reg_tokens",
          "_synth_skipped", "RW", "_synth_doc", "_synth_parts", "_synth_keys", "source_forms_of")
#: sass_rw's constants the crate copies, stamped by their values (native_lib.value_text)
CONSTANTS = ("SYNTH_SKIP", "LEARNED_SKIP", "_SYNTH_OVERLAY", "_CBANK_INDEX_ROOTS",
             "_CBANK_INDEX_RE", "_UNKNOWN_STICKY_ROOTS", "_PAIRED_F32", "_F32_SCALAR_RE")
#: the other sass_rw names the ported functions read: sass_rw_rules' objects (that module is
#: stamped whole) and sass_rw's plumbing, watched for a rebinding only. ``classify`` is here
#: because main's operand_roles(text) without ``rw`` asks the module's current classify, so a
#: replaced one (a wrapper, a test's fake) must turn the port off; and so are the two parts'
#: aliases, which operand_roles hands to sass_rw_roles.
WATCHED = ("GUARD_RE", "REG_RE", "RULES", "UNKNOWN_DEP_WIDTH", "_MMA_REG_ROOTS", "_MMA_SHAPE_ROOTS",
           "_mma_oracle_floor", "_is_pred_tok", "_is_reg_tok", "_reg", "_tok_ctx", "_load256_mask",
           "_loadg", "_unknown_default", "operand_shape", "parse_inst", "regs_in", "_guess",
           "_resource_state", "classify", "sass_rw_rules", "sass_rw_roles")


def _sass_rw():
    return sys.modules["sass_rw"]


def _rules():
    return sys.modules["sass_rw_rules"]


def _roles():
    return sys.modules["sass_rw_roles"]


def _imported_is_on_disk():
    """None while each of the three modules' files on disk holds the bytes sass_rw's import ran,
    else why. sass_rw ran its own file only as the compile of the bytes it hashed, and each part from
    the bytes it read and hashed (_load_part), so with the files unchanged the stamp's read of them
    (native_lib.canon_module, and _code_is_source for sass_rw's own functions) reads the code that
    runs."""
    sr = _sass_rw()
    ran = ((sr.__file__, sr._SOURCE_SHA256), (sr.sass_rw_rules.__file__, sr._RULES_PART_SHA256),
           (sr.sass_rw_roles.__file__, sr._ROLES_PART_SHA256))
    try:
        changed = [os.path.basename(p) for p, sha in ran if sr._file_sha256(p) != sha]
    except OSError as e:
        return "the Python source cannot be read (%s)" % e
    return None if not changed else (
        "the Python source changed on disk since it was imported (%s; restart the process)"
        % ", ".join(changed))


_LAZY = {}
# its own lock, because _load_verified reads PORT while it holds _LOAD_LOCK; fork-safe, so a fork
# while another thread holds it does not leave the child blocked at its first _lazy("PORT")
_LAZY_LOCK = _fresh_lock()


def __getattr__(name):
    """PORT and STATS, made at their first use, because native_lib imports ctypes, which a process
    with SASSRW_NATIVE=0 never imports. PORT is the port's stamp (native_lib.Library over the
    Python the crate copies); it is never load()ed, because _load_verified loads the library. STATS
    counts each call site's answers and refusals; the refusals by design are a row the Rust side
    hands to Python (domain), a misaligned spec whose census Python keeps, register names the
    crate's ids cannot hold, and a guess Python raises."""
    if name not in ("PORT", "STATS"):
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    return _lazy(name)


def _lazy(name):
    """PORT or STATS, made at the first use of either (this module's own code reads them here,
    because a bare global name never reaches a module's __getattr__). Both become module globals
    then, so a later ``sassrw_native.STATS`` (sass_rw reads it at every call) is a plain lookup."""
    with _LAZY_LOCK:
        if name not in _LAZY:
            import native_lib  # noqa: PLC0415 -- imports ctypes
            _LAZY["PORT"] = native_lib.Library(
                "sassrw", _CRATE_DIR, ABI, lambda: os.environ.get(ENV_LIB),
                [(_sass_rw, PORTED + CONSTANTS), (_rules, None), (_roles, None)],
                tell=("sass_rw.classify and operand_roles", ENV_MODE))
            _LAZY["STATS"] = native_lib.Stats(
                "sassrw", expected=("domain:", "misaligned:", "names:", "guess:"))
            globals().update(_LAZY)
        return _LAZY[name]


# ---------------------------------------------------------------------------
# Watching the ported Python
# ---------------------------------------------------------------------------

_MISSING = object()
#: module -> {name: the object sass_rw's import bound it to}
_WATCHED = {}
_MODULE_OK = {}
#: every watched name of the three modules is still bound to its original object
MODULES_OK = False


class _Watched(types.ModuleType):
    """A watched module: a write of a watched name recomputes MODULES_OK."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        _recheck(self, name)

    def __delattr__(self, name):
        super().__delattr__(name)
        _recheck(self, name)


def _recheck(mod, name):
    global MODULES_OK
    names = _WATCHED.get(mod)
    if names is None or name not in names:
        return
    d = vars(mod)
    _MODULE_OK[mod] = all(d.get(n, _MISSING) is o for n, o in names.items())
    MODULES_OK = all(_MODULE_OK.values())


def watch(imported):
    """Watch the three modules, given as sass_rw's import left them ({module: dict of its names}):
    in sass_rw the names the port reads, in its two parts every name but the dunders. A module
    already watched is skipped, so a call per classify costs a few lookups."""
    global MODULES_OK
    if all(mod in _WATCHED for mod in imported):
        return
    for mod, names in imported.items():
        if mod in _WATCHED:
            continue
        keep = PORTED + CONSTANTS + WATCHED if mod.__name__ == "sass_rw" else [
            n for n in names if not n.startswith("__")]
        _WATCHED[mod] = {n: names[n] for n in keep if n in names}
        if type(mod) is types.ModuleType:
            mod.__class__ = _Watched
        # a module of another class cannot be watched, so the port never runs for it
        _MODULE_OK[mod] = type(mod) is _Watched and all(
            vars(mod).get(n, _MISSING) is o for n, o in _WATCHED[mod].items())
    MODULES_OK = all(_MODULE_OK.values())


def forget():
    """Forget the watch of the three modules and every cached library, so that the next call
    loads the library again, checks its stamp against the Python imported now, and watches that
    Python. sass_rw calls it at the end of each import of its module body, because a reload
    (importlib.reload) writes the module's dict directly, which neither the watch nor the cached
    library would see."""
    global MODULES_OK, _FAST_LIB_KEY, _FAST_LIB
    with _LOAD_LOCK:
        _WATCHED.clear()
        _MODULE_OK.clear()
        MODULES_OK = False
        _LIB_CACHE.clear()
        _FAST_LIB_KEY = None
        _FAST_LIB = None


def _verify_walk_off() -> bool:
    """verify_barriers' off switch VB_NATIVE_WALK=0 (anything but unset, 1, auto or a shadow mode), parsed
    as verify_barriers.native_walk_mode parses it; this module cannot import verify_barriers, which imports
    sass_rw. Under that switch verify_barriers imports nothing native and no ctypes (docs/perf/NATIVE_WALKS.md),
    and it classifies through sass_rw, so libsassrw is off too unless SASSRW_NATIVE asks for it."""
    m = (os.environ.get("VB_NATIVE_WALK") or "").strip().lower() or "1"
    return m not in ("1", "auto", "shadow", "shadow-strict")


def _regflow_off() -> bool:
    """regflow's legacy switch REGFLOW_NATIVE=0 (#5824), parsed as regflow_native.mode parses it. It promises
    the legacy Python passes alone, with neither ctypes nor native_lib imported (test_regflow_native.py), and
    regflow classifies through sass_rw, so libsassrw is off too unless SASSRW_NATIVE asks for it."""
    return (os.environ.get("REGFLOW_NATIVE") or "").strip().lower() == "0"


def _native_off_switch() -> str | None:
    """The switch that turns libsassrw off while SASSRW_NATIVE is unset, or None."""
    if _verify_walk_off():
        return "VB_NATIVE_WALK"
    if _regflow_off():
        return "REGFLOW_NATIVE"
    return None


def mode() -> str:
    """Return the normalized SASSRW_NATIVE mode knob. Unset (a blank value reads as unset, as it always has
    here), it is the default, except under verify_barriers' off switch VB_NATIVE_WALK=0 or regflow's
    REGFLOW_NATIVE=0, where it is "0"; set, SASSRW_NATIVE is the finer switch and says alone."""
    raw = (os.environ.get("SASSRW_NATIVE") or "").strip().lower()
    if not raw:
        return "0" if _native_off_switch() else DEFAULT_MODE
    return raw if raw in MODES else "0"


def default_cache_dir() -> str:
    """Return the user cache directory for compiled .srw images."""
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = os.path.expanduser(xdg) if xdg else os.path.expanduser("~/.cache")
    return os.path.join(base, "cudaexplorer", "sassrw")


def expected_src_hash() -> int | None:
    """The 64-bit FNV-1a digest the library's srw_src_hash must give for the crate's sources: for
    every .rs file under src, sub-folders included, sorted by its path below src written with "/",
    the path's UTF-8 bytes, one NUL, the file's length as a u64 little-endian, and the file's bytes
    (lib.rs's SRC_HASH). The length says where a file ends, so nothing in one file can pass for the
    start of the next. A name with a part that starts with a dot (an editor's lock file) is no
    source. None when there is no src folder or no file in it. Raises OSError when a file cannot
    be read."""
    if not _SRC_DIR.is_dir():
        return None
    names = [p.relative_to(_SRC_DIR) for p in _SRC_DIR.rglob("*.rs")]
    files = sorted((name.as_posix().encode("utf-8"), _SRC_DIR / name) for name in names
                   if not any(part.startswith(".") for part in name.parts))
    if not files:
        return None
    h = 0xCBF29CE484222325
    prime = 0x0100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    for name, path in files:
        body = path.read_bytes()
        data = name + b"\0" + struct.pack("<Q", len(body)) + body
        for byte in data:
            h = ((h ^ byte) * prime) & mask
    return h


def cache_path(sha_hex: str, src_hash: int) -> str:
    """The image file of the artifact whose sha256 is ``sha_hex``, built by the library whose
    srw_src_hash is ``src_hash``: ``<default_cache_dir>/<sha256>-<src hash as 16 hex>.srw``, so
    two libraries keep two images instead of replacing each other's."""
    return os.path.join(default_cache_dir(), "%s-%016x.srw" % (sha_hex, src_hash))


def default_lib_path() -> Path:
    """Return the standard release cdylib path inside the monorepo."""
    ext = "dylib" if sys.platform == "darwin" else "so"
    return _CRATE_DIR / "target" / "release" / f"libsassrw.{ext}"


def lib_path() -> Path:
    """The library this process loads: SASSRW_NATIVE_LIB when set, else the crate's release
    build, whether or not a file is there yet."""
    override = (os.environ.get(ENV_LIB) or "").strip()
    return Path(override) if override else default_lib_path()


def _reg_name(reg_id: int) -> str:
    kind = (reg_id >> 24) & 0xFF
    num = reg_id & 0xFFFF
    if kind < 4:
        table = _KIND_TABLES[kind]
        if num < len(table):
            return table[num]
        return f"{_KIND_PREFIXES[kind]}{num}"
    return f"?{num}"


def reg_id_of(name: str) -> int | None:
    """The crate's id of a register name (kind << 24 | number), or None when the name has no id
    that reads back as the same name: digits that are not ASCII, a leading zero (``R01`` would read
    as R1), or a number above 0xFFFF (it would spill into the kind bits)."""
    rid = _REG_TO_ID.get(name)
    if rid is not None or type(name) is not str:
        return rid
    for kind, prefix in ((1, "UR"), (3, "UP"), (0, "R"), (2, "P")):
        if name.startswith(prefix):
            digits = name[len(prefix):]
            if (not digits.isascii() or not digits.isdigit()
                    or (len(digits) > 1 and digits[0] == "0") or int(digits) > 0xFFFF):
                return None
            return (kind << 24) | int(digits)
    return None


class _NativeLib:
    """Verified ctypes handle for libsassrw."""

    def __init__(self, path: str, cdll, ctypes_mod):
        self.path = path
        self.cdll = cdll
        self._ct = ctypes_mod
        self._tls = threading.local()
        #: the library's srw_src_hash, which names its images (cache_path) and fast-load entries
        self.src_hash = None
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        ct = self._ct
        c_u8_p = ct.POINTER(ct.c_uint8)
        c_u32_p = ct.POINTER(ct.c_uint32)
        c_i32_p = ct.POINTER(ct.c_int32)
        c_sz_p = ct.POINTER(ct.c_size_t)
        c_u8_pp = ct.POINTER(c_u8_p)

        fn = self.cdll
        fn.srw_abi.argtypes = []
        fn.srw_abi.restype = ct.c_uint32
        fn.srw_src_hash.argtypes = []
        fn.srw_src_hash.restype = ct.c_uint64
        fn.srw_free_buf.argtypes = [c_u8_p, ct.c_size_t]
        fn.srw_free_buf.restype = None
        fn.srw_last_error.argtypes = [c_sz_p]
        fn.srw_last_error.restype = c_u8_p
        fn.srw_last_misaligned.argtypes = [c_sz_p]
        fn.srw_last_misaligned.restype = c_u8_p

        fn.srw_store_open_srw.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t]
        fn.srw_store_open_srw.restype = ct.c_void_p
        fn.srw_store_build_bytes.argtypes = [c_u8_p, ct.c_size_t]
        fn.srw_store_build_bytes.restype = ct.c_void_p
        fn.srw_store_load_synth.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, c_u8_p]
        fn.srw_store_load_synth.restype = ct.c_void_p
        fn.srw_store_persist.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t]
        fn.srw_store_persist.restype = ct.c_int32
        fn.srw_store_free.argtypes = [ct.c_void_p]
        fn.srw_store_free.restype = None
        # c_char_p passes a bytes object's own buffer, so the artifact is not copied
        fn.srw_store_build_artifact.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint8]
        fn.srw_store_build_artifact.restype = ct.c_void_p
        fn.srw_store_image_id.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64),
                                          ct.POINTER(ct.c_uint64)]
        fn.srw_store_image_id.restype = ct.c_int32
        # the MMA width table is optional: without it sass_rw_rules builds its memo from SYNTH
        self.has_mma_table = hasattr(fn, "srw_store_mma_table")
        if self.has_mma_table:
            fn.srw_store_mma_table.argtypes = [ct.c_void_p, c_u8_pp, c_sz_p]
            fn.srw_store_mma_table.restype = ct.c_int32

        fn.srw_store_counts.argtypes = [ct.c_void_p, c_u32_p]
        fn.srw_store_counts.restype = ct.c_int32
        fn.srw_store_meta_json_slice.argtypes = [ct.c_void_p, c_sz_p]
        fn.srw_store_meta_json_slice.restype = c_u8_p

        for name in (
            "srw_store_spec_key_at",
            "srw_store_form_key_at",
            "srw_store_barrier_key_at",
            "srw_store_vk_at",
        ):
            attr = getattr(fn, name)
            attr.argtypes = [ct.c_void_p, ct.c_uint32, c_sz_p]
            attr.restype = c_u8_p

        for name in (
            "srw_store_contains_spec_key",
            "srw_store_contains_barrier",
            "srw_store_has_vk",
        ):
            attr = getattr(fn, name)
            attr.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t]
            attr.restype = ct.c_int32

        fn.srw_store_vk_status.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t, c_u32_p, c_u32_p, c_sz_p,
        ]
        fn.srw_store_vk_status.restype = c_u8_p
        fn.srw_store_vk_keys.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t, c_u8_pp, c_sz_p,
        ]
        fn.srw_store_vk_keys.restype = ct.c_int32
        fn.srw_store_lookup_spec.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t, c_u8_pp, c_sz_p,
        ]
        fn.srw_store_lookup_spec.restype = ct.c_int32
        fn.srw_store_lookup_source_form.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t, c_u8_p, ct.c_size_t, c_u32_p,
        ]
        fn.srw_store_lookup_source_form.restype = ct.c_int32

        fn.srw_classify_into.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t,
            ct.c_uint8, ct.c_uint8, ct.c_uint8,
            c_u32_p, ct.c_size_t, c_sz_p,
        ]
        fn.srw_classify_into.restype = ct.c_int32

        fn.srw_classify_batch.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_char_p), c_sz_p, ct.c_size_t,
            ct.c_uint8, ct.c_uint8, ct.c_uint8,
            c_u8_pp, c_sz_p,
        ]
        fn.srw_classify_batch.restype = ct.c_int32

        fn.srw_operand_roles_into.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_size_t,
            c_u32_p, ct.c_size_t, c_u32_p, ct.c_size_t,
            ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8,
            c_i32_p, ct.c_size_t, c_sz_p,
        ]
        fn.srw_operand_roles_into.restype = ct.c_int32

    def last_error(self) -> str:
        ct = self._ct
        n = ct.c_size_t()
        ptr = self.cdll.srw_last_error(ct.byref(n))
        if not ptr or n.value == 0:
            return ""
        return ct.string_at(ptr, n.value).decode("utf-8", errors="replace")

    def last_misaligned(self) -> str:
        ct = self._ct
        n = ct.c_size_t()
        ptr = self.cdll.srw_last_misaligned(ct.byref(n))
        if not ptr or n.value == 0:
            return ""
        return ct.string_at(ptr, n.value).decode("utf-8", errors="replace")

    def _scratch(self):
        tls = self._tls
        if not hasattr(tls, "u32_cap"):
            ct = self._ct
            tls.u32_cap = 256
            tls.u32_mv = array.array("I", [0]) * tls.u32_cap
            tls.u32_buf = (ct.c_uint32 * tls.u32_cap).from_buffer(tls.u32_mv)
            tls.i32_cap = 512
            tls.i32_mv = array.array("i", [0]) * tls.i32_cap
            tls.i32_buf = (ct.c_int32 * tls.i32_cap).from_buffer(tls.i32_mv)
            tls.form_cap = 32
            tls.form_buf = (ct.c_uint8 * (tls.form_cap * 2))()
            tls.sz_out = ct.c_size_t()
            tls.u32_out = ct.c_uint32()
            tls.counts = (ct.c_uint32 * 4)()
        return tls

    def open_srw(self, cache_path: str, expected_sha_hex: str = "") -> "RustSrwStore | None":
        pb = os.fspath(cache_path).encode("utf-8")
        sb = expected_sha_hex.encode("ascii")
        ptr = self.cdll.srw_store_open_srw(pb, len(pb), sb, len(sb))
        if not ptr:
            return None
        return RustSrwStore(self, ptr)

    def build_from_bytes(self, raw_bytes: bytes) -> "RustSrwStore":
        ct = self._ct
        arr = (ct.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes) if raw_bytes else (ct.c_uint8 * 1)()
        ptr = self.cdll.srw_store_build_bytes(arr, len(raw_bytes))
        if not ptr:
            raise RuntimeError(f"sassrw build_from_bytes failed: {self.last_error()}")
        return RustSrwStore(self, ptr)

    def build_artifact(self, raw: bytes, gz: bool) -> tuple["RustSrwStore | None", str | None]:
        """(the in-memory store of the rw_synth artifact ``raw``, None), or (None, why) when Rust
        does not take this artifact (plan section 1.6), and Python must parse it. ``gz`` says the
        artifact's path ends in .gz, as sass_rw.load_synth decides it."""
        ptr = self.cdll.srw_store_build_artifact(raw, len(raw), 1 if gz else 0)
        if not ptr:
            return None, self.last_error() or "srw_store_build_artifact refused the artifact"
        return RustSrwStore(self, ptr), None

    def load_synth(self, path: str, cache_dir: str | None = None) -> tuple["RustSrwStore", bool]:
        ct = self._ct
        pb = os.fspath(path).encode("utf-8")
        cb = os.fspath(cache_dir).encode("utf-8") if cache_dir else b""
        hit = ct.c_uint8()
        ptr = self.cdll.srw_store_load_synth(pb, len(pb), cb, len(cb), ct.byref(hit))
        if not ptr:
            raise RuntimeError(f"sassrw load_synth({path}) failed: {self.last_error()}")
        return RustSrwStore(self, ptr), bool(hit.value)

    def classify(
        self,
        store: "RustSrwStore | None",
        text: str,
        *,
        prefer_rule: bool = True,
        has_learned: bool = False,
        apply_forms: bool = True,
    ):
        ct = self._ct
        tls = self._scratch()
        tb = text.encode("utf-8")
        st_ptr = store._ptr if store is not None else None
        rc = self.cdll.srw_classify_into(
            st_ptr,
            tb,
            len(tb),
            1 if prefer_rule else 0,
            1 if has_learned else 0,
            1 if apply_forms else 0,
            tls.u32_buf,
            tls.u32_cap,
            ct.byref(tls.sz_out),
        )
        if rc == -2:
            need = max(tls.sz_out.value, 64)
            tls.u32_cap = need
            tls.u32_mv = array.array("I", [0]) * need
            tls.u32_buf = (ct.c_uint32 * need).from_buffer(tls.u32_mv)
            rc = self.cdll.srw_classify_into(
                st_ptr,
                tb,
                len(tb),
                1 if prefer_rule else 0,
                1 if has_learned else 0,
                1 if apply_forms else 0,
                tls.u32_buf,
                tls.u32_cap,
                ct.byref(tls.sz_out),
            )
        if rc != 0:
            # a failed call (-1: bad arguments or a caught panic) is a status, never a raise, so
            # the caller can give Python's answer (classify below)
            return (-1, "failed", set(), set(), False, False, False, None)
        mv = tls.u32_mv
        status, tier, unknown, barrier, guessed, misaligned_bit = _flags(mv[0])
        if status == 1:
            return (1, "need_learned", set(), set(), False, False, False, None)
        if status != 0:
            return (-1, "failed", set(), set(), False, False, False, None)
        misaligned = self.last_misaligned() if misaligned_bit else None
        nr = mv[1]
        nw = mv[2]
        id_map = _ID_TO_REG
        reads = {id_map.get(v) or _reg_name(v) for v in mv[3:3 + nr]}
        writes = {id_map.get(v) or _reg_name(v) for v in mv[3 + nr:3 + nr + nw]}
        return (0, tier, reads, writes, unknown, barrier, guessed, misaligned)

    def classify_batch(
        self,
        store: "RustSrwStore | None",
        texts: list[str],
        *,
        prefer_rule: bool = True,
        has_learned: bool = False,
        apply_forms: bool = True,
    ):
        if not texts:
            return []
        ct = self._ct
        encoded = [t.encode("utf-8") for t in texts]
        n = len(encoded)
        ptrs = (ct.c_char_p * n)(*encoded)
        lens = (ct.c_size_t * n)(*(len(b) for b in encoded))
        out_ptr = ct.POINTER(ct.c_uint8)()
        out_len = ct.c_size_t()
        st_ptr = store._ptr if store is not None else None
        rc = self.cdll.srw_classify_batch(
            st_ptr,
            ptrs,
            lens,
            n,
            1 if prefer_rule else 0,
            1 if has_learned else 0,
            1 if apply_forms else 0,
            ct.byref(out_ptr),
            ct.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"srw_classify_batch failed ({rc})")
        try:
            raw = ct.string_at(out_ptr, out_len.value)
        finally:
            if out_ptr:
                self.cdll.srw_free_buf(out_ptr, out_len.value)
        words = memoryview(raw).cast("I")
        pos = 0
        results = []
        for _ in range(n):
            flags = words[pos]
            nr = words[pos + 1]
            nw = words[pos + 2]
            pos += 3
            status, tier, unknown, barrier, guessed, misaligned = _flags(flags)
            # a record Python must answer (status 1, or a misaligned or zero-width spec)
            if status != 0 or misaligned:
                pos += nr + nw
                results.append((1, "need_learned", set(), set(), False, False, False))
                continue
            reads = {_reg_name(words[pos + i]) for i in range(nr)}
            writes = {_reg_name(words[pos + nr + i]) for i in range(nw)}
            pos += nr + nw
            results.append((0, tier, reads, writes, unknown, barrier, guessed))
        return results

    def operand_roles(
        self,
        store: "RustSrwStore | None",
        text: str,
        *,
        rw_reads=None,
        rw_writes=None,
        prefer_rule: bool = True,
        allow_guess: bool = False,
        has_learned: bool = False,
        apply_forms: bool = True,
        want_all_srcs: bool = False,
    ):
        ct = self._ct
        tls = self._scratch()
        tb = text.encode("utf-8")
        st_ptr = store._ptr if store is not None else None
        use_ov = 0
        r_arr = None
        w_arr = None
        nr_ov = 0
        nw_ov = 0
        if rw_reads is not None and rw_writes is not None:
            r_ids = []
            for r in rw_reads:
                rid = reg_id_of(r)
                if rid is None:
                    return (1, {}, {}, {}, "")
                r_ids.append(rid)
            w_ids = []
            for w in rw_writes:
                wid = reg_id_of(w)
                if wid is None:
                    return (1, {}, {}, {}, "")
                w_ids.append(wid)
            use_ov = 1
            nr_ov = len(r_ids)
            nw_ov = len(w_ids)
            r_arr = (ct.c_uint32 * nr_ov)(*r_ids) if nr_ov else None
            w_arr = (ct.c_uint32 * nw_ov)(*w_ids) if nw_ov else None

        rc = self.cdll.srw_operand_roles_into(
            st_ptr,
            tb,
            len(tb),
            r_arr,
            nr_ov,
            w_arr,
            nw_ov,
            use_ov,
            1 if prefer_rule else 0,
            1 if allow_guess else 0,
            1 if has_learned else 0,
            1 if apply_forms else 0,
            1 if want_all_srcs else 0,
            tls.i32_buf,
            tls.i32_cap,
            ct.byref(tls.sz_out),
        )
        if rc == -2:
            need = max(tls.sz_out.value, 128)
            tls.i32_cap = need
            tls.i32_mv = array.array("i", [0]) * need
            tls.i32_buf = (ct.c_int32 * need).from_buffer(tls.i32_mv)
            rc = self.cdll.srw_operand_roles_into(
                st_ptr,
                tb,
                len(tb),
                r_arr,
                nr_ov,
                w_arr,
                nw_ov,
                use_ov,
                1 if prefer_rule else 0,
                1 if allow_guess else 0,
                1 if has_learned else 0,
                1 if apply_forms else 0,
                1 if want_all_srcs else 0,
                tls.i32_buf,
                tls.i32_cap,
                ct.byref(tls.sz_out),
            )
        if rc != 0:
            return (-1, {}, {}, {}, "")    # a failed call: a status, never a raise
        buf = tls.i32_mv
        # out[0] (lib.rs srw_operand_roles_into): 0 done, 1 Python answers, 2 a guess not allowed
        status = buf[0]
        if status == 1:
            return (1, {}, {}, {}, "")
        if status == 2:
            return (2, {}, {}, {}, self.last_error())
        if status != 0:
            return (-1, {}, {}, {}, "")
        nd = buf[1]
        ns = buf[2]
        na = buf[3]
        pos = 4
        id_map = _ID_TO_REG
        dests = {}
        for _ in range(nd):
            rid = buf[pos] & 0xFFFFFFFF
            dests[id_map.get(rid) or _reg_name(rid)] = (buf[pos + 1], buf[pos + 2])
            pos += 3
        srcs = {}
        for _ in range(ns):
            rid = buf[pos] & 0xFFFFFFFF
            srcs[id_map.get(rid) or _reg_name(rid)] = (
                _CTX_NAMES[buf[pos + 1]],
                buf[pos + 2],
                buf[pos + 3],
            )
            pos += 4
        all_srcs = {}
        if want_all_srcs:
            for _ in range(na):
                rid = buf[pos] & 0xFFFFFFFF
                reg = id_map.get(rid) or _reg_name(rid)
                cnt = buf[pos + 1]
                pos += 2
                lst = []
                for _j in range(cnt):
                    lst.append((_CTX_NAMES[buf[pos]], buf[pos + 1], buf[pos + 2]))
                    pos += 3
                all_srcs[reg] = lst
        return (0, dests, srcs, all_srcs, "")


_U32 = struct.Struct("<I")
_WIDTH = struct.Struct("<BBHH")     # ordinal, 0, w_w, w_r


def _mma_table_of(raw: bytes) -> dict:
    """srw_store_mma_table's buffer as the memo's table: a u32 row count, then per row a u8 is_reg,
    the opcode and the shape each as a u32 length and its bytes (the shape empty for a register
    MMA, its V letters removed), a u32 width count and that many widths (u8 ordinal, u8 0, u16 w_w,
    u16 w_r). Keyed as sass_rw_rules._mma_table_key keys it."""
    (rows,) = _U32.unpack_from(raw, 0)
    pos, table = 4, {}
    for _ in range(rows):
        is_reg = raw[pos]
        (n,) = _U32.unpack_from(raw, pos + 1)
        opc = raw[pos + 5:pos + 5 + n].decode("utf-8")
        pos += 5 + n
        (n,) = _U32.unpack_from(raw, pos)
        shape = raw[pos + 4:pos + 4 + n].decode("utf-8")
        pos += 4 + n
        (n,) = _U32.unpack_from(raw, pos)
        pos += 4
        row = {}
        for _ in range(n):
            ordinal, _zero, w_w, w_r = _WIDTH.unpack_from(raw, pos)
            pos += _WIDTH.size
            row[ordinal] = (w_w, w_r)
        table[opc if is_reg else (opc, shape)] = row
    return table


def _utf8(key: str) -> bytes | None:
    """``key``'s UTF-8 bytes, or None for a str that has none (a lone surrogate such as
    "\\ud800"). No table key is such a str, so the store's lookups treat it as absent, as main's
    dicts and sets do, where an encode would raise UnicodeEncodeError."""
    try:
        return key.encode("utf-8")
    except UnicodeEncodeError:
        return None


class RustSrwStore:
    """Python wrapper owning a native mmap'd or in-memory SrwStore handle: the one owner of its
    pointer. Neither copyable nor picklable, because two owners of one pointer would free it twice;
    share the object instead. There is no close(): the handle is freed only when the object is
    collected, and every native call holds the object (a method's ``self``, a call's ``store``
    argument, a proxy's ``_store``) for the whole call, so no thread can free a handle another
    thread is using. Drop the last reference to release the file."""

    def __init__(self, lib: _NativeLib, ptr: int):
        self.lib = lib
        self._ptr = ptr
        ct = lib._ct
        counts = (ct.c_uint32 * 4)()
        if lib.cdll.srw_store_counts(ptr, counts) != 0:
            lib.cdll.srw_store_free(ptr)
            self._ptr = 0
            raise RuntimeError("srw_store_counts failed")
        self.n_specs = counts[0]
        self.n_forms = counts[1]
        self.n_barriers = counts[2]
        self.n_vks = counts[3]
        #: the MMA width table sass_rw.load_synth installed as the state's memo with this store,
        #: compared by identity (sass_rw._native_store_for_state); None when it installed none
        self.mma_memo = None

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            try:
                self.lib.cdll.srw_store_free(ptr)
            except Exception:  # noqa: BLE001 -- at interpreter exit ctypes may be gone already
                pass

    def __copy__(self):
        raise TypeError("a RustSrwStore owns its image: share it, never copy it")

    def __deepcopy__(self, memo):
        raise TypeError("a RustSrwStore owns its image: share it, never copy it")

    def __reduce__(self):
        raise TypeError("a RustSrwStore owns its image and cannot be pickled")

    def image_id(self) -> tuple[int, int]:
        """(builder, digest) from the image's header: the srw_src_hash of the library that built
        it and the digest of the whole file (plan section 1.3), which the fast-load audit entry
        names. Raises RuntimeError when the library refuses the call."""
        ct = self.lib._ct
        builder, digest = ct.c_uint64(), ct.c_uint64()
        if self.lib.cdll.srw_store_image_id(self._ptr, ct.byref(builder), ct.byref(digest)) != 0:
            raise RuntimeError("srw_store_image_id failed")
        return builder.value, digest.value

    def mma_table(self) -> dict | None:
        """The MMA width table as sass_rw_rules._mma_oracle_widths keys its memo (_mma_table_key:
        the opcode for a register MMA, else (opcode, shape without V)), each row {ordinal: (w_w,
        w_r)}; None when the library has no srw_store_mma_table or the call fails, and then the
        memo is built from SYNTH as before."""
        if not self.lib.has_mma_table:
            return None
        ct = self.lib._ct
        out_ptr = ct.POINTER(ct.c_uint8)()
        out_len = ct.c_size_t()
        rc = self.lib.cdll.srw_store_mma_table(self._ptr, ct.byref(out_ptr), ct.byref(out_len))
        if rc != 1:
            return None
        try:
            raw = ct.string_at(out_ptr, out_len.value)
        finally:
            if out_ptr:
                self.lib.cdll.srw_free_buf(out_ptr, out_len.value)
        try:
            return _mma_table_of(raw)
        except (struct.error, IndexError, UnicodeDecodeError):
            return None     # a buffer not of section 1.2's layout: Python builds the memo

    def persist_atomic(self, cache_path: str) -> bool:
        pb = os.fspath(cache_path).encode("utf-8")
        return self.lib.cdll.srw_store_persist(self._ptr, pb, len(pb)) == 0

    def meta_dict(self) -> dict:
        ct = self.lib._ct
        tls = self.lib._scratch()
        ptr = self.lib.cdll.srw_store_meta_json_slice(self._ptr, ct.byref(tls.sz_out))
        if not ptr:
            return {}
        return json.loads(ct.string_at(ptr, tls.sz_out.value).decode("utf-8"))

    def _slice_str(self, fn, idx: int) -> str:
        ct = self.lib._ct
        tls = self.lib._scratch()
        ptr = fn(self._ptr, idx, ct.byref(tls.sz_out))
        if not ptr:
            raise IndexError(idx)
        return ct.string_at(ptr, tls.sz_out.value).decode("utf-8")

    def spec_key_at(self, idx: int) -> str:
        return self._slice_str(self.lib.cdll.srw_store_spec_key_at, idx)

    def form_key_at(self, idx: int) -> str:
        return self._slice_str(self.lib.cdll.srw_store_form_key_at, idx)

    def barrier_key_at(self, idx: int) -> str:
        return self._slice_str(self.lib.cdll.srw_store_barrier_key_at, idx)

    def vk_at(self, idx: int) -> str:
        return self._slice_str(self.lib.cdll.srw_store_vk_at, idx)

    def contains_spec(self, key: str) -> bool:
        kb = _utf8(key)
        if kb is None:
            return False
        return self.lib.cdll.srw_store_contains_spec_key(self._ptr, kb, len(kb)) == 1

    def contains_barrier(self, key: str) -> bool:
        kb = _utf8(key)
        if kb is None:
            return False
        return self.lib.cdll.srw_store_contains_barrier(self._ptr, kb, len(kb)) == 1

    def has_vk(self, vk: str) -> bool:
        vb = _utf8(vk)
        if vb is None:
            return False
        return self.lib.cdll.srw_store_has_vk(self._ptr, vb, len(vb)) == 1

    def vk_status(self, vk: str):
        ct = self.lib._ct
        tls = self.lib._scratch()
        vb = _utf8(vk)
        if vb is None:
            return None
        probed = ct.c_uint32()
        evicted = ct.c_uint32()
        ptr = self.lib.cdll.srw_store_vk_status(
            self._ptr, vb, len(vb), ct.byref(probed), ct.byref(evicted), ct.byref(tls.sz_out),
        )
        if not ptr:
            return None
        st = ct.string_at(ptr, tls.sz_out.value).decode("utf-8")
        return [st, probed.value, evicted.value]

    def vk_keys(self, vk: str) -> list[int] | None:
        ct = self.lib._ct
        vb = _utf8(vk)
        if vb is None:
            return None
        out_ptr = ct.POINTER(ct.c_uint8)()
        out_len = ct.c_size_t()
        rc = self.lib.cdll.srw_store_vk_keys(
            self._ptr, vb, len(vb), ct.byref(out_ptr), ct.byref(out_len),
        )
        if rc == 0:
            return None
        if rc < 0:
            raise RuntimeError("srw_store_vk_keys failed")
        try:
            raw = ct.string_at(out_ptr, out_len.value)
        finally:
            if out_ptr:
                self.lib.cdll.srw_free_buf(out_ptr, out_len.value)
        return list(memoryview(raw).cast("I"))

    def lookup_spec(self, key: str) -> dict[str, list[dict]] | None:
        ct = self.lib._ct
        kb = _utf8(key)
        if kb is None:
            return None
        out_ptr = ct.POINTER(ct.c_uint8)()
        out_len = ct.c_size_t()
        rc = self.lib.cdll.srw_store_lookup_spec(
            self._ptr, kb, len(kb), ct.byref(out_ptr), ct.byref(out_len),
        )
        if rc == 0:
            return None
        if rc < 0:
            raise RuntimeError("srw_store_lookup_spec failed")
        try:
            raw = ct.string_at(out_ptr, out_len.value)
        finally:
            if out_ptr:
                self.lib.cdll.srw_free_buf(out_ptr, out_len.value)
        mv = memoryview(raw)
        n_pos = struct.unpack_from("<I", mv, 0)[0]
        off = 4
        out: dict[str, list[dict]] = {}
        for _ in range(n_pos):
            ps_len = struct.unpack_from("<I", mv, off)[0]
            off += 4
            ps = bytes(mv[off:off + ps_len]).decode("utf-8")
            off += ps_len
            n_ent = struct.unpack_from("<I", mv, off)[0]
            off += 4
            entries = []
            for _j in range(n_ent):
                op, sub, w_w, w_r, _pad, n_val, conf = _ENTRY_STRUCT.unpack_from(mv, off)
                off += _ENTRY_STRUCT.size
                entries.append({
                    "op": op,
                    "sub": sub,
                    "w_w": w_w,
                    "w_r": w_r,
                    "n": n_val,
                    "conf": conf,
                })
            out[ps] = entries
        return out

    def lookup_source_form(self, form_key: str) -> frozenset[tuple[int, int]] | None:
        ct = self.lib._ct
        tls = self.lib._scratch()
        fb = _utf8(form_key)
        if fb is None:
            return None
        rc = self.lib.cdll.srw_store_lookup_source_form(
            self._ptr, fb, len(fb), tls.form_buf, tls.form_cap, ct.byref(tls.u32_out),
        )
        if rc == -2:
            need = max(tls.u32_out.value, 16)
            tls.form_cap = need
            tls.form_buf = (ct.c_uint8 * (need * 2))()
            rc = self.lib.cdll.srw_store_lookup_source_form(
                self._ptr, fb, len(fb), tls.form_buf, tls.form_cap, ct.byref(tls.u32_out),
            )
        if rc == 0:
            return None
        if rc < 0:
            raise RuntimeError("srw_store_lookup_source_form failed")
        cnt = tls.u32_out.value
        buf = tls.form_buf
        return frozenset((buf[i * 2], buf[i * 2 + 1]) for i in range(cnt))


class SrwSpecMap(collections.abc.Mapping):
    """Read-only Mapping proxy backed by a mmap'd RustSrwStore."""

    def __init__(self, store: RustSrwStore):
        self._store = store

    def __len__(self) -> int:
        return self._store.n_specs

    def __iter__(self):
        store = self._store
        for i in range(store.n_specs):
            yield store.spec_key_at(i)

    def __contains__(self, key) -> bool:
        if not isinstance(key, str):
            return False
        return self._store.contains_spec(key)

    def __getitem__(self, key: str):
        if not isinstance(key, str):
            raise KeyError(key)
        val = self._store.lookup_spec(key)
        if val is None:
            raise KeyError(key)
        return val

    def get(self, key, default=None):
        if not isinstance(key, str):
            return default
        val = self._store.lookup_spec(key)
        return default if val is None else val


class SrwBarriersSet(collections.abc.Set):
    """Read-only Set proxy backed by a mmap'd RustSrwStore. Set operations give plain sets."""

    def __init__(self, store: RustSrwStore):
        self._store = store

    @classmethod
    def _from_iterable(cls, it):
        # collections.abc.Set builds an operation's result with cls(it), which would hand an
        # iterable to __init__ as the store; a plain set is what the Python table gives
        return set(it)

    def __len__(self) -> int:
        return self._store.n_barriers

    def __iter__(self):
        store = self._store
        for i in range(store.n_barriers):
            yield store.barrier_key_at(i)

    def __contains__(self, key) -> bool:
        if not isinstance(key, str):
            return False
        return self._store.contains_barrier(key)

    def copy(self) -> set[str]:
        return set(self)


class SrwSourceFormsMap(collections.abc.Mapping):
    """Read-only source_forms Mapping proxy backed by a mmap'd RustSrwStore."""

    def __init__(self, store: RustSrwStore):
        self._store = store

    def __len__(self) -> int:
        return self._store.n_forms

    def __iter__(self):
        store = self._store
        for i in range(store.n_forms):
            yield store.form_key_at(i)

    def __contains__(self, key) -> bool:
        if not isinstance(key, str):
            return False
        return self._store.lookup_source_form(key) is not None

    def __getitem__(self, key: str):
        if not isinstance(key, str):
            raise KeyError(key)
        val = self._store.lookup_source_form(key)
        if val is None:
            raise KeyError(key)
        return val

    def get(self, key, default=None):
        if not isinstance(key, str):
            return default
        val = self._store.lookup_source_form(key)
        return default if val is None else val


class SrwVkKeysMap(collections.abc.Mapping):
    """Read-only vk_keys Mapping proxy backed by a mmap'd RustSrwStore."""

    def __init__(self, store: RustSrwStore):
        self._store = store

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __iter__(self):
        store = self._store
        for i in range(store.n_vks):
            vk = store.vk_at(i)
            if store.has_vk(vk):
                yield vk

    def __contains__(self, key) -> bool:
        if not isinstance(key, str):
            return False
        return self._store.has_vk(key)

    def __getitem__(self, key: str):
        if not isinstance(key, str):
            raise KeyError(key)
        val = self._store.vk_keys(key)
        if val is None:
            raise KeyError(key)
        return val


class SrwVkStatusMap(collections.abc.Mapping):
    """Read-only vk_status Mapping proxy backed by a mmap'd RustSrwStore."""

    def __init__(self, store: RustSrwStore):
        self._store = store

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __iter__(self):
        store = self._store
        for i in range(store.n_vks):
            vk = store.vk_at(i)
            if store.vk_status(vk) is not None:
                yield vk

    def __contains__(self, key) -> bool:
        if not isinstance(key, str):
            return False
        return self._store.vk_status(key) is not None

    def __getitem__(self, key: str):
        if not isinstance(key, str):
            raise KeyError(key)
        val = self._store.vk_status(key)
        if val is None:
            raise KeyError(key)
        return val


#: why the last load refused, for load_status
_LAST_WHY: str | None = None


def _fail_or_none(explicit: bool, mode_val: str, msg: str):
    global _LAST_WHY
    _LAST_WHY = msg
    if explicit:
        raise RuntimeError(f"{ENV_LIB} ({msg})")
    if mode_val == "shadow-strict":
        raise RuntimeError(f"SASSRW_NATIVE=shadow-strict requires libsassrw ({msg})")
    _LOG.warning("sassrw_native unavailable (%s); using pure Python", msg)
    # the scheduler's log line for a native walk that cannot run, which the release check reads
    import native_lib  # noqa: PLC0415 -- a native mode, so ctypes may be imported
    native_lib.tell_python("libsassrw", msg, "sass_rw.classify and operand_roles", ENV_MODE)
    return None


def _load_verified(override: str, mode_val: str) -> "_NativeLib | None":
    """Load and verify libsassrw from explicit override or default target/release path."""
    explicit = bool(override)
    target = Path(override) if explicit else default_lib_path()
    try:
        st = target.stat()
    except OSError as exc:
        return _fail_or_none(explicit, mode_val, f"missing or unreadable {target}: {exc}")
    if not target.is_file():
        return _fail_or_none(explicit, mode_val, f"not a regular file: {target}")

    resolved = str(target.resolve())
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    with _LOAD_LOCK:
        cached = _LIB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        import ctypes  # noqa: PLC0415 -- never imported when SASSRW_NATIVE=0
        try:
            cdll = ctypes.CDLL(resolved)
        except OSError as exc:
            return _fail_or_none(explicit, mode_val, f"dlopen failed for {target}: {exc}")
        for sym in ("srw_abi", "srw_src_hash", "srw_free_buf", "srw_store_open_srw", "srw_classify_into"):
            if not hasattr(cdll, sym):
                return _fail_or_none(explicit, mode_val, f"missing symbol {sym} in {target}")
        cdll.srw_abi.argtypes = []
        cdll.srw_abi.restype = ctypes.c_uint32
        cdll.srw_src_hash.argtypes = []
        cdll.srw_src_hash.restype = ctypes.c_uint64
        got_abi = int(cdll.srw_abi())
        if got_abi != ABI:
            return _fail_or_none(
                explicit,
                mode_val,
                f"ABI mismatch in {target}: got {got_abi}, expected {ABI}",
            )
        try:
            want_hash = expected_src_hash()
        except OSError as exc:
            return _fail_or_none(explicit, mode_val, f"the crate's sources cannot be read: {exc}")
        got_hash = int(cdll.srw_src_hash())
        if want_hash is not None and got_hash != want_hash:
            return _fail_or_none(
                explicit,
                mode_val,
                f"stale SRC_HASH in {target}: got {got_hash:#018x}, expected {want_hash:#018x}",
            )
        why = _port_refusal(cdll, ctypes, target)
        if why is not None:
            return _fail_or_none(explicit, mode_val, why)
        try:
            lib = _NativeLib(resolved, cdll, ctypes)
        except AttributeError as exc:     # an export of section 1 is missing
            return _fail_or_none(explicit, mode_val, f"missing symbol in {target}: {exc}")
        lib.src_hash = got_hash
        _LIB_CACHE[cache_key] = lib
        return lib


def _port_refusal(cdll, ctypes, target) -> str | None:
    """Why the library at ``target`` may not answer for the Python this process imported, else
    None: its REF_SHA (srw_ref_sha) is not the stamp of sass_rw's ported functions and constants
    and its two parts (PORT.ref_sha()), or a ported object is not its module's own, or the modules'
    files on disk are not the bytes the import ran (_imported_is_on_disk). The stamp hashes the
    objects sass_rw's import bound (sass_rw._IMPORTED), not the live names, so a test's patch of
    a name at the first load does not refuse the library for the whole process: the per-call
    guards (MODULES_OK, RULES.intact) keep the port off while a patch is in place. A ported
    function's code or defaults changed in place before the first load is in the stamp, so that
    load is refused, and get() keeps the refusal. The files are checked
    before the stamp is read, so an edit on disk is told as one (a stamp of an edited file reads
    as "patched", which tell_python skips), and again after it, so a change during that read is
    seen too."""
    if not hasattr(cdll, "srw_ref_sha"):
        return f"missing symbol srw_ref_sha in {target}"
    sr = sys.modules.get("sass_rw")
    imported = getattr(sr, "_IMPORTED", None)
    if imported is None:
        return "sass_rw is not imported, so the port's stamp cannot be checked"
    stale = _imported_is_on_disk()
    if stale is not None:
        return stale
    cdll.srw_ref_sha.argtypes = [ctypes.c_char_p]
    cdll.srw_ref_sha.restype = None
    buf = ctypes.create_string_buffer(65)
    cdll.srw_ref_sha(buf)
    got = buf.value.decode("ascii", "replace")
    try:
        names = imported[sr]
        objs = [(sr, {n: names[n] for n in PORTED + CONSTANTS}),
                (sr.sass_rw_rules, {}), (sr.sass_rw_roles, {})]
        want = _lazy("PORT").ref_sha(objs)
    except (KeyError, ValueError) as exc:
        return f"the port's stamp cannot be computed ({type(exc).__name__}: {exc})"
    stale = _imported_is_on_disk()
    if stale is not None:
        return stale
    if want is None:
        return ("patched: a ported object is a wrapper, not the module's own, or its source "
                "is unreadable")
    if got != want:
        return (f"stale REF_SHA in {target}: the library is ported from {got[:12]}, the Python is "
                f"{want[:12]} (port the change, then sassrw_native.py --write and rebuild)")
    return None


_FAST_LIB_KEY: tuple[str, str] | None = None
_FAST_LIB: "_NativeLib | None" = None


def get() -> "_NativeLib | None":
    """Return the verified native library handle, or None when disabled/unavailable."""
    global _FAST_LIB_KEY, _FAST_LIB
    m = mode()
    if m == "0":
        return None
    override = (os.environ.get("SASSRW_NATIVE_LIB") or "").strip()
    key = (m, override)
    if not override and _FAST_LIB_KEY == key:
        return _FAST_LIB
    lib = _load_verified(override, m)
    if not override:
        _FAST_LIB_KEY = key
        _FAST_LIB = lib
    return lib


def load_status() -> tuple["_NativeLib | None", str | None]:
    """(the library, None) when it loads for this process's knobs, else (None, why): for
    native_smoke, which prints why. An explicit SASSRW_NATIVE_LIB that refuses is a why here, not a
    raise."""
    if mode() == "0":
        switch = ENV_MODE if (os.environ.get(ENV_MODE) or "").strip() else _native_off_switch()
        return None, f"{switch}=0 runs Python"
    try:
        lib = get()
    except RuntimeError as exc:
        return None, str(exc)
    if lib is None:
        return None, _LAST_WHY or "libsassrw did not load"
    return lib, None


# ---------------------------------------------------------------------------
# The calls sass_rw makes: (answer, None), or (None, why) when Python must answer
# ---------------------------------------------------------------------------

#: the Rust side's "Python answers this one" (status 1): the learned tier would answer, the text lies
#: outside the domain the port is proven on (parse.rs text_in_domain), an image width out of range,
#: or a zero-width synth entry
_HANDED = "domain: handed to Python"


def _failed(what: str) -> str:
    """A call that failed (-1: bad arguments or a caught panic): told once in the log. STATS
    raises on it under shadow-strict, because "failed:" is no refusal by design."""
    import native_lib  # noqa: PLC0415 -- loaded with the library already
    why = f"failed: {what} returned an error"
    native_lib.tell_python("libsassrw", why, "sass_rw.classify and operand_roles", ENV_MODE)
    return why


def classify(lib: _NativeLib, store: "RustSrwStore | None", text: str, prefer_rule: bool,
             has_learned: bool):
    """((tier, reads, writes, unknown, barrier, guessed), None) from the Rust port, or (None, why)
    when Python must answer the row: text that is not ASCII, a row the Rust side hands over
    (status 1, a zero-width spec among its reasons), a misaligned spec (bit 11, whose census
    LEARNED_MISALIGNED Python keeps), a failed call."""
    if not text.isascii():
        return None, _HANDED + " (non-ASCII text)"
    status, tier, reads, writes, unknown, barrier, guessed, misaligned = lib.classify(
        store, text, prefer_rule=prefer_rule, has_learned=has_learned, apply_forms=True)
    if status == -1:
        return None, _failed("srw_classify_into")
    if status == 1:
        return None, _HANDED
    if misaligned is not None:
        return None, "misaligned: a misaligned spec, which Python counts"
    return (tier, reads, writes, unknown, barrier, guessed), None


def operand_roles(lib: _NativeLib, store: "RustSrwStore | None", text: str, reads, writes,
                  want_all: bool, allow_guess: bool, has_learned: bool, prefer_rule: bool = True):
    """((dests, srcs, all_srcs), None) for the row, or (None, why). ``reads`` and ``writes`` are
    the row's sets (a passed-in RW's), or both None for the port to classify the row itself. A
    register without an id sends the whole call to Python: dropping it would change the answer.
    sass_rw always classifies with ``prefer_rule``; the parity tests ask both ways."""
    if not text.isascii():
        return None, _HANDED + " (non-ASCII text)"
    if reads is not None and writes is not None and (
            any(reg_id_of(r) is None for r in reads) or any(reg_id_of(w) is None for w in writes)):
        return None, "names: a register name the crate's ids cannot hold"
    status, dests, srcs, all_srcs, opc = lib.operand_roles(
        store, text, rw_reads=reads, rw_writes=writes, prefer_rule=prefer_rule,
        allow_guess=allow_guess, has_learned=has_learned, apply_forms=True,
        want_all_srcs=want_all)
    if status == -1:
        return None, _failed("srw_operand_roles_into")
    if status == 1:
        return None, _HANDED
    if status == 2:
        return None, f"guess: {opc} is a guess, which Python raises"
    return (dests, srcs, all_srcs), None


if __name__ == "__main__":
    # --stamp: print the sha the crate's REF_SHA must hold; --write: write it
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sass_rw  # noqa: F401,E402 -- the modules PORT stamps
    sha = _lazy("PORT").ref_sha()
    if sha is None:
        sys.exit("sassrw_native: a ported object is not its module's own or its source is unreadable")
    if "--write" in sys.argv:
        (_CRATE_DIR / "REF_SHA").write_text(sha + "\n")
        print("wrote %s: %s" % (_CRATE_DIR / "REF_SHA", sha))
    else:
        print(sha)

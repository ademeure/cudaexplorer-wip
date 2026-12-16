"""NVRTC compilation and its memory and disk caches; CUDA bindings load lazily, so this
imports on a CPU-only host."""
from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import contextvars
import errno
import functools
import hashlib
import json
import os
import pwd
import re
import stat
import tempfile
import time

from rsi_core import identity
from rsi_core.arches import device_sm_arch

from kerneltools.cuda_toolchain import (TOOLKIT_VERSION, compiled_nvrtc_identity, ensure_nvrtc,
                                        identity_of_files, numeric_version, nvrtc_identity,
                                        nvrtc_version)
from kerneltools.gpu_arch import normalize_sm_arch
from kerneltools.include_jail import (CHROOT_DIR_ENV, CHROOT_USER_ENV, JAIL_ENV, JAIL_HINT,
                                      CompileStopped, JailUnavailable, chroot_dir, chroot_user,
                                      compile_jailed, include_dirs, jail_backend, jail_required,
                                      jail_tag, landlock_abi)
from kerneltools.nvrtc_compile import compile_in_process as _compile_in_process
from ._compile_helpers import (
    _cache_put,
    _compile_cache,
    _detect_cuda_include,
    _make_define_header,
)


def _parse_truthy_env(raw: str | None) -> bool:
    """"", "0", "false", "no", "off" (any case) are False; anything else True."""
    if raw is None:
        return False
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


_NVRTC_DEBUG = _parse_truthy_env(os.environ.get("KBOX_DEBUG_COMPILE"))


def _truncate_nvrtc_log(log_str: str, cap: int) -> str:
    """Bound the log, keeping the first error and the trailing summary (else head and tail)."""
    if len(log_str) <= cap:
        return log_str
    lines = log_str.splitlines()
    err_idx = next((i for i, ln in enumerate(lines) if "error" in ln.lower()
                    and "warning" not in ln.lower()), None)
    head_budget = cap // 2
    tail_budget = cap - head_budget
    if err_idx is not None:
        start = max(0, err_idx - 2)
        head = "\n".join(lines[start:])
        head = head[:head_budget]
    else:
        head = log_str[:head_budget]
    tail = log_str[-tail_budget:]
    return head + "\n...[truncated — middle dropped]\n" + tail


def _get_sm_arch():
    override = os.environ.get("KBOX_NVRTC_TARGET_ARCH")
    if override:
        return normalize_sm_arch(override)
    from cuda.bindings import driver as cu
    from . import vmm
    # Establish the thread's context before querying its device.
    dev = vmm.ensure_context()
    err, major = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
    vmm._check(err, "cuDeviceGetAttribute")
    err, minor = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
    vmm._check(err, "cuDeviceGetAttribute")
    name = ""
    try:
        err, raw_name = cu.cuDeviceGetName(256, dev)
        if isinstance(raw_name, bytes):
            name = raw_name.decode(errors="replace")
        else:
            name = str(raw_name)
    except Exception:
        name = ""
    return device_sm_arch(name, major, minor)


def _scrub_container_path(p: str) -> str:
    """Show operator container paths as submitted.cu; sibling includes resolve separately."""
    if not p:
        return "submitted.cu"
    for prefix in ("/tmp/", "/opt/", "/root/", "/pkg/",
                   "/var/", "/usr/", "/private/"):
        if p.startswith(prefix):
            return "submitted.cu"
    return p


# The folders a worker of this process put its socket in (kbox-sock-<euid> in whatever temp dir the host
# set), added by _worker_spawn as it names a socket there. A worker's stderr names its socket
# ("Listening on <socket>"), so every scrubbed text, and the worker's stderr as a session reads it
# (_session_worker), shows each such folder as <sock-dir>.
_SOCK_DIRS: set = set()


def _hide_sock_dirs(text: str) -> str:
    """``text`` with each socket folder of this process's workers shown as <sock-dir>, exactly as named.
    The longest goes first, so a folder inside another recorded one is hidden whole (round 5)."""
    for folder in sorted(_SOCK_DIRS, key=len, reverse=True):
        text = text.replace(folder + "/", "<sock-dir>/")
    return text


def _scrub_paths_in_text(text: str) -> str:
    if not text:
        return text
    import re
    # the socket folders first: a temp dir ending in /tmp would otherwise meet the rule below inside the
    # folder and leave the host folder in front of <container-path>
    text = _hide_sock_dirs(text)
    _PATH_RE = re.compile(
        r"/(?:tmp|opt|root|pkg|var|usr|private)/"
        r"(?:kbox|kernelbox|\.modal|tmp)/?"
        r"[^\s\"':,)\]]*")
    return _PATH_RE.sub("<container-path>", text)


def _scrub_strings(obj, _depth=0):
    """Scrub every string recursively (dicts and lists in place), nesting bounded at 12."""
    if _depth > 12:  # cycles or pathological nesting
        return obj
    if isinstance(obj, str):
        return _scrub_paths_in_text(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            obj[k] = _scrub_strings(v, _depth + 1)
        return obj
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = _scrub_strings(v, _depth + 1)
        return obj
    if isinstance(obj, tuple):
        return tuple(_scrub_strings(v, _depth + 1) for v in obj)
    return obj


# NVRTC has no <math.h>, so INFINITY and NAN are undefined; predefining them would pre-empt a
# source's own fallback under one cache key. The refusal says what to write.
_INF_NAN_UNDEFINED = ('identifier "INFINITY" is undefined',
                      'identifier "NAN" is undefined')
_INF_NAN_HINT = ("NVRTC has no <math.h>: use __int_as_float(0x7f800000) (inf) / "
                 "__int_as_float(0x7fffffff) (nan), or include <cuda/std/cmath>")


# _cuda_include_list's answer by the variables it reads: a toolkit installed while the process
# runs is found by the next process, as a library mapped here is the one it keeps compiling with
_INCLUDE_LISTS: dict = {}


def _cuda_include_list() -> list:
    where = (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"))
    got = _INCLUDE_LISTS.get(where)
    if got is None:
        cuda_inc = _detect_cuda_include()
        got = _INCLUDE_LISTS[where] = (
            () if not cuda_inc else (cuda_inc,) if isinstance(cuda_inc, str) else tuple(cuda_inc))
    return list(got)


def resolve_math(math=None) -> list:
    """A user build's ``math`` choice as the math switches NVRTC gets: None or "fast" is the
    product default (``--use_fast_math``, owner ruling 10-14), "ieee" the opt-out (nvcc's
    IEEE defaults spelled out), a list of switches goes through ``with_default_math`` (a
    single precision switch keeps fast math and overrides only its own setting)."""
    from rsi_core.mathmode import NO_FAST_MATH, with_default_math
    if math is None or math == "fast":
        return with_default_math(None)
    if math == "ieee":
        return with_default_math([NO_FAST_MATH])
    if isinstance(math, (list, tuple)) and all(isinstance(f, str) for f in math):
        return _math_opts(with_default_math(list(math)))
    raise ValueError(f"math must be 'fast', 'ieee' or a list of math switches "
                     f"(--use_fast_math, --ftz=, --prec-div=, --prec-sqrt=, --fmad=), "
                     f"got {math!r}")


#: the run_cubin@1 / MCP ``math`` key: absent is fast
WIRE_MATH = ("fast", "ieee")
#: how a reply names the MCP opt-out
WIRE_OPT_OUT = 'math: "ieee"'


def check_wire_math(math, *, label: str | None = None, kernel_source: bool = True):
    """A request's ``math`` key -> "fast", "ieee" or None (absent: fast). It applies to a
    kernel_source compile only: a cubin was built already, with whatever math built it."""
    if math is None:
        return None
    name = f"{label}.math" if label else "math"
    if not isinstance(math, str) or math not in WIRE_MATH:
        raise ValueError(f'{name} must be "fast" or "ieee" (absent: fast), got {math!r}')
    if not kernel_source:
        raise ValueError(f"{name} is for kernel_source items: a cubins item is "
                         "built already, with the math its own compile used")
    return math


def _math_opts(math_flags) -> list:
    """The math switches a compile passes: None is the product default (fast math); a list
    is literal ([] is no switch: IEEE). Nothing but math switches: any other option could
    widen the include jail or change the build behind the cache key."""
    from rsi_core.mathmode import math_mode, with_default_math
    if math_flags is None:
        return with_default_math(None)
    flags = list(math_flags)
    for f in flags:
        if not isinstance(f, str) or len(math_mode([f])["flags"]) != 1:
            raise ValueError(
                f"math switch {f!r} is not one of --use_fast_math, --ftz=, "
                "--prec-div=, --prec-sqrt=, --fmad= (with =true or =false)")
    return flags


#: nvrtcResult's NVRTC_ERROR_COMPILATION: the source itself does not compile, so the same source
#: fails the same way again under the same NVRTC; every other status (out of memory, a program
#: that could not be created, ...) may pass on a retry. nvrtc_compile's RuntimeError for a failed
#: compile carries the status as ``nvrtc_status`` (an int), and stays a RuntimeError, which the
#: compile wire names as its error_type.
NVRTC_ERROR_COMPILATION = 6


class _ReadSet(identity.Reads):
    """The read set of an include scan beside a build: identity.Reads, plus the directories the
    scan looked in, which settled() also checks."""
    __slots__ = ("_watch",)

    def __init__(self, files=None, absent=None, cwd=None):
        super().__init__(files, absent, cwd)
        self._watch = None            # (directories, limit) a scan beside its build looked in

    @classmethod
    def capture(cls, files, absent, cwd=None, watch=None):
        """The set a scan found, or None when a place it looked in has filled since."""
        out = cls(files, identity.absent_marks(absent), cwd)
        out._watch = watch
        return out if out.still_absent() else None

    def settled(self) -> bool:
        """After the build: whether nothing the scan saw has changed since, not even and back,
        so the bytes it hashed are the bytes the build read. A scan that ran beside the build may
        also have looked after it read, so the directories it looked in must not have changed
        since shortly before the build started."""
        return super().settled() and (self._watch is None or _dirs_settled(*self._watch, set()))


# The read sets of the compiles run inside _reads_of_builds(), in this context only: a list of
# _ReadSet, or None for a compile whose reads are unknown.
_READS = contextvars.ContextVar("kbox_nvrtc_reads", default=None)


@contextlib.contextmanager
def _reads_of_builds():
    sink = []
    token = _READS.set(sink)
    try:
        yield sink
    finally:
        _READS.reset(token)


def _report_reads(reads) -> None:
    sink = _READS.get()
    if sink is not None:
        sink.append(reads)


# The NVRTC identity each compile inside _compilers_of_builds() ran with, in this context only:
# a list of identities, None for a compiler that could not be named.
_COMPILED_BY = contextvars.ContextVar("kbox_nvrtc_compiled_by", default=None)


@contextlib.contextmanager
def _compilers_of_builds():
    sink = []
    token = _COMPILED_BY.set(sink)
    try:
        yield sink
    finally:
        _COMPILED_BY.reset(token)


# The files of the NVRTC the last jailed child compiled with, [library, builtins]. A child maps
# them afresh, so a later child runs what those paths hold then, and lookups name that.
_JAILED_NVRTC: list = []


def _jailed_identity():
    if not _JAILED_NVRTC:
        return None             # no child has said yet, so nothing may answer for one
    try:
        return identity.tool(_JAILED_NVRTC[0], [_JAILED_NVRTC[1]])
    except OSError:
        return None


_PINNED = numeric_version(TOOLKIT_VERSION)[:2]


def _lookup_identity(jailed):
    """The identity of the NVRTC a compile of this request would run with, or None when it
    cannot be named (nothing may then be reused). A compiler that is not the pinned one is
    refused here as ensure_nvrtc refuses it, so a hit never answers for a compile that would
    have been refused."""
    if jailed:
        return _jailed_identity()
    ident = nvrtc_identity()
    if ident is not None and nvrtc_version() != _PINNED:
        ensure_nvrtc()          # NvrtcMismatch unless KBOX_CUDA_STRICT=0 or KBOX_NVRTC_ALLOW_MISMATCH
    return ident


def _merged_reads(sink):
    """One read set for the builds a sink saw; None when one is unknown. A sink that saw none
    (a compile with no file) gives the empty set: its text, in the key, is all it read."""
    return identity.Reads.merge(sink)


def _reads_current(reads) -> bool:
    return reads is not None and reads.current()


# An include as a directive line starts: "#" or its digraph "%:", then the header name's opener
# (a quote or an angle bracket; anything else is a name a macro computes).
_GAP = rb'(?:[ \t\v\f\r]|\0\n)'         # a space, or a newline inside a comment
_INCLUDE_RE = re.compile(rb'^[ \t\v\f\r]*(?:#|%:)' + _GAP + rb'*include(?:_next)?\b' + _GAP + rb'*(.?)',
                         re.M)
# A computed name the scan follows: one macro, alone or called with one argument made of names,
# numbers, dots and slashes (CUTLASS's CUDA_STD_HEADER(cstdint), thrust's file names).
_COMPUTED_RE = re.compile(rb'([A-Za-z_][A-Za-z0-9_]*)[ \t\v\f\r]*'
                          rb'(?:\([ \t\v\f\r]*([A-Za-z0-9_./]+)[ \t\v\f\r]*\))?[ \t\v\f\r\0]*')
# (a parameter list and a body run on across a comment's newline, which _directive_text marks
# with a NUL, as the preprocessor reads them)
_DEFINE_RE = re.compile(
    rb'^[ \t\v\f\r]*(?:#|%:)' + _GAP + rb'*define' + _GAP + rb'+([A-Za-z_][A-Za-z0-9_]*)'
    rb'(\((?:[^)\n]|(?<=\0)\n)*\))?((?:[^\n]|(?<=\0)\n)*)', re.M)
# __has_include asks whether a file exists, which is a read of that name too; as the operand of
# defined or #ifdef it only asks whether the feature exists.
_HAS_INCLUDE_RE = re.compile(rb'\b__has_include(?:_next)?\b[ \t\v\f\r]*(\()?[ \t\v\f\r]*(.?)')
_FEATURE_TEST_RE = re.compile(
    rb'(?:\bdefined[ \t\v\f\r]*\(?|(?:#|%:)[ \t\v\f\r]*ifn?def)[ \t\v\f\r]*$')
# A condition's text, whose names a pasted __has_include could be built from.
# (it runs on across a comment's newline, which _directive_text marks with a NUL)
_CONDITION_RE = re.compile(rb'^[ \t\v\f\r]*(?:#|%:)' + _GAP + rb'*(?:el)?if\b((?:[^\n]|(?<=\0)\n)*)',
                           re.M)
_HAS_INCLUDE_NAMES = (b"__has_include", b"__has_include_next")
# A piece of __has_include written as a name of its own, which pasting can join into it: one that
# is __has or longer, or one of the four pieces the shorter prefixes leave over (__h is a common
# name, so prefixes alone would not do). Any file holding one makes the reads unknown, whatever
# pastes it; _pasted_existence_check covers splits into shorter pieces.
_HAS_INCLUDE_PIECE_RE = re.compile(
    rb'\b(?:__has(?:_(?:i(?:n(?:c(?:l(?:u(?:d(?:e(?:_(?:n(?:e(?:x)?)?)?)?)?)?)?)?)?)?)?)?'
    rb'|_?h?a?s_include(?:_next)?)\b(?<!\b__has_include)(?<!\b__has_include_next)')
# What hides a directive or fakes one: comments, string and character literals (a raw string may
# span lines), and numbers, whose digit separators would otherwise open a character literal. The
# lookahead turns away every other position at once, which makes the scan four times faster.
_LEXEME_RE = re.compile(rb"""(?=[/"'0-9uULR])(?:
    (?P<block>/\*.*?(?:\*/|\Z))
  | (?P<line>//[^\n]*)
  | (?P<raw>(?<![A-Za-z0-9_])(?:u8|[uUL])?R"(?P<delim>[^()\\\s"]{0,16})\(.*?\)(?P=delim)")
  | (?P<str>"(?:\\.|[^"\\\n])*"?)
  | (?P<num>\b[0-9](?:[eEpP][+-]|[0-9A-Za-z_.]|'[0-9A-Za-z_])*)
  | (?P<chr>'(?:\\.|[^'\\\n])*'?))
""", re.S | re.X)


def _blank(m):
    kind = m.lastgroup if m.lastgroup != "delim" else "raw"
    if kind == "raw":                # its lines are not directives (keeping them only adds some)
        return b" " + b"\n" * m.group(0).count(b"\n")
    if kind == "block":
        # NVRTC reads both "#/*\n*/include" and "x; /*\n*/ #include" as directives, so a
        # comment's newline ends a line and also counts as space within a directive (_GAP)
        return b" " + b"\0\n" * m.group(0).count(b"\n")
    return b" " if kind == "line" else m.group(0)


def _directive_text(text):
    """The text as the preprocessor reads directives in it: lines spliced, each comment a space
    (with its newlines marked), raw strings reduced to their newlines, and other literals kept
    whole so a quote or a comment marker inside one changes nothing."""
    return _LEXEME_RE.sub(_blank, text.replace(b"\\\r\n", b"").replace(b"\\\n", b""))


def _cwd():
    try:
        return os.getcwd()
    except OSError:
        return None             # removed under the process: nothing resolves against it


def _main_dir(source_path):
    """Where NVRTC looks first for the main file's quoted includes: beside it, unless its name was
    scrubbed to a bare submitted.cu, which NVRTC resolves against the working directory (None
    when that is gone)."""
    name = _scrub_container_path(os.path.abspath(source_path))
    return os.path.dirname(name) if os.path.isabs(name) else _cwd()


def _include_names(text):
    """A file's includes and __has_include queries, as (opener, name) for a literal name and
    (None, (macro, its argument or None)) for a name a macro computes; the file's macro
    definitions, as (name, parameter list or None, body); and the texts of its conditions
    (#if, #elif). None when a name is computed in a way the scan cannot follow."""
    text = _directive_text(text)
    # every piece holds one of these, which most files lack (a search for them is quick)
    if (b"__has" in text or b"s_include" in text) and _HAS_INCLUDE_PIECE_RE.search(text):
        return None
    found = [(m.group(1), m.start(1), m.end(), True) for m in _INCLUDE_RE.finditer(text)]
    for m in _HAS_INCLUDE_RE.finditer(text) if b"__has_include" in text else ():
        if m.group(1) is None:
            line_start = text.rfind(b"\n", 0, m.start()) + 1
            if _FEATURE_TEST_RE.search(text, line_start, m.start()):
                continue                        # defined(__has_include): is the feature there
            return None                         # an alias: HAS("x") asks through a macro
        found.append((m.group(2), m.start(2), m.end(), False))
    names = []
    for opener, start, at, directive in found:
        line_end = text.find(b"\n", at)
        line_end = len(text) if line_end < 0 else line_end
        close = {b'"': b'"', b"<": b">"}.get(opener)
        if close is None:
            m = _COMPUTED_RE.fullmatch(text, start, line_end) if directive else None
            if m is None:
                return None
            names.append((None, (m.group(1), m.group(2))))
            continue
        end = text.find(close, at)
        if end < 0 or end > line_end:
            return None                         # a broken name
        name = text[at:end]
        if opener == b"<" and re.search(rb"[\s\0]", name):
            # a comment inside <...> is part of the name to NVRTC, but blanked here
            return None
        names.append((opener, os.fsdecode(name)))
    conditions = tuple(m.group(1) for m in _CONDITION_RE.finditer(text))
    return names, [m.groups() for m in _DEFINE_RE.finditer(text)], conditions


@functools.lru_cache(maxsize=1)
def _predefined():
    """What NVRTC defines before the first line: its builtin header's macros, as the names and as
    {name: [(parameter list or None, body)]}, read from the builtins libraries beside each NVRTC
    the process loaded; None when one has none."""
    from kerneltools.cuda_toolchain import ensure_nvrtc
    try:
        libs = ensure_nvrtc(strict=False).get("loaded_libs") or []
    except Exception:                                   # noqa: BLE001
        return None
    defs: dict = {}
    for lib in {os.path.realpath(p) for p in libs}:
        where = os.path.dirname(lib)
        try:
            # a toolkit names it after the full version, the pip wheel after a minor one
            builtins = [n for n in os.listdir(where) if n.startswith("libnvrtc-builtins.so")]
            if not builtins:
                return None
            for name in builtins:
                with open(os.path.join(where, name), "rb") as fh:
                    for m in re.finditer(rb'#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)'
                                         rb'(\([^)\n]*\))?([^\n\0]*)', fh.read()):
                        defs.setdefault(m.group(1), []).append((m.group(2), m.group(3)))
        except OSError:
            return None
    return (frozenset(defs), defs) if defs else None


def _predefined_macros():
    got = _predefined()
    return None if got is None else got[0]


def _pasted_existence_check(conditions, defines) -> bool:
    """Whether a condition (#if, #elif; ``conditions`` are their texts) could ask whether a file
    exists through a name pasted together (CAT(__h, as_, include)("x.cuh")), which no scan of the
    text can follow. Expanding a condition only joins tokens written in its own text or in the
    macros it can reach, through any definition of any name either holds (NVRTC's builtins too),
    so the answer is True when one of those macros pastes (## or %:%:) and the names in all of
    them can spell __has_include or __has_include_next. Which arguments a macro pastes is not
    worked out: an alias, a macro handed to another or a variadic one all paste what they reach.
    A parameter's name in a body is no name of its own, since every use of it is replaced."""
    predefined = _predefined()
    if predefined is None:
        return True
    seen, pastes = set(), False
    todo = [t for c in conditions for t in _IDENT_RE.findall(c)]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for params, body in [*defines.get(name, ()), *predefined[1].get(name, ())]:
            body = body or b""
            pastes = pastes or b"##" in body or b"%:%:" in body
            # a parameter's name in its body stands for the argument, whose names are counted
            # where the call is written; __VA_ARGS__ likewise
            own = set(_IDENT_RE.findall(params or b"")) | {b"__VA_ARGS__", b"__VA_OPT__"}
            todo.extend(t for t in _IDENT_RE.findall(body) if t not in own)
    return pastes and _spells_has_include(
        {t for t in seen if t not in _HAS_INCLUDE_NAMES and any(t in n for n in _HAS_INCLUDE_NAMES)})


def _spells_has_include(pieces) -> bool:
    """Whether names from ``pieces``, pasted one after another, can spell __has_include or
    __has_include_next."""
    for target in _HAS_INCLUDE_NAMES:
        ends = [True] + [False] * len(target)
        for i in range(len(target)):
            if ends[i]:
                for piece in pieces:
                    if target.startswith(piece, i):
                        ends[i + len(piece)] = True
        if ends[-1]:
            return True
    return False


_IDENT_RE = re.compile(rb'[A-Za-z_][A-Za-z0-9_]*')
_PP_TOKEN_RE = re.compile(rb'\.?[0-9](?:[eEpP][+-]|[0-9A-Za-z_.])*|([A-Za-z_][A-Za-z0-9_]*)')
_HEADER_BODY_RE = re.compile(rb'[ \t\v\f\r]*(?:<([^<>"\s#\0]*)>|"([^"\\\n\0]*)")[ \t\v\f\r\0]*')


# A macro body the scan expands inside a header name: names, numbers, dots and slashes.
_PLAIN_BODY_RE = re.compile(rb'[ \t\v\f\r]*([A-Za-z0-9_./]*)[ \t\v\f\r\0]*')
_MAX_SPELLINGS = 256
# Names in the form compilers give the macros their front end defines (__CUDACC_VER_MAJOR__,
# __CUDA_ARCH__, __cplusplus), which no builtin header lists: a file may define one too, but its
# value is not the one NVRTC uses.
_FRONT_END_RE = re.compile(rb'__[A-Za-z0-9_]*__|__cplusplus')


def _segments(text):
    """The tokens of a header name's inside, each with the text before it: [(gap, token, whether
    it is a name)], and a last segment holding what follows the last token. A body is tokenized
    once, as the preprocessor does when it reads the definition, so an argument put in for a
    parameter stays its own token (in <x.SUFFIX> with x = 1, SUFFIX is still a name)."""
    out, at = [], 0
    for t in _PP_TOKEN_RE.finditer(text):
        out.append((text[at:t.start()], t.group(0), t.group(1) is not None))
        at = t.end()
    out.append((text[at:], b"", False))
    return out


def _spellings(segments, defines, predefined, depth=0):
    """Every spelling a header name's inside (_segments) can expand to: each name in it as every
    definition any file of the set gives it, and as itself where it may be undefined. None when a
    name could expand some other way: one NVRTC defines, one starting with "_" that no file
    defines or that has the form of a front end's own (the compiler may define it), or a macro
    whose body is more than names, numbers, dots and slashes."""
    if depth > 8:
        return None
    out = {b""}
    for gap, token, is_name in segments:
        alts = {token}
        if is_name:
            defs = defines.get(token, ())
            if token in predefined or (token.startswith(b"_") and not defs) or \
                    _FRONT_END_RE.fullmatch(token):
                return None
            for params, body in defs:
                m = _PLAIN_BODY_RE.fullmatch(body)
                sub = None if params is not None or m is None else \
                    _spellings(_segments(m.group(1)), defines, predefined, depth + 1)
                if sub is None:
                    return None
                alts |= sub
        out = {o + gap + a for o in out for a in alts}
        if len(out) > _MAX_SPELLINGS:
            return None
    return out


# _expansions' answer when the macro has no definition in the files found so far: a file the
# scan has yet to read may define it
_PENDING = "pending"


def _expansions(macro, arg, defines):
    """The header names ``#include macro`` or ``#include macro(arg)`` can stand for, through every
    definition of the macro in any file of the set; _PENDING while no file of the set defines it;
    None unless each definition is a header name whose inside _spellings() can follow, with
    ``arg`` put in for its one parameter."""
    predefined = _predefined_macros()
    if predefined is None or macro in predefined or _FRONT_END_RE.fullmatch(macro):
        return None
    if not defines.get(macro):
        return _PENDING
    out = set()
    for params, body in defines[macro]:
        m = _HEADER_BODY_RE.fullmatch(body)
        if m is None or (params is None) != (arg is None):
            return None
        if m.group(2) is not None:              # a string literal: nothing in it is replaced
            out.add((b'"', m.group(2)))
            continue
        inside = _segments(m.group(1))
        if params is not None:
            plist = params[1:-1].split(b",")
            param = plist[0].strip()
            if len(plist) != 1 or not _IDENT_RE.fullmatch(param):
                return None
            put = _segments(arg)
            done = []
            for gap, token, is_name in inside:
                if is_name and token == param:
                    done.append((gap, b"", False))
                    done.extend(put[:-1])
                    done.append((put[-1][0], b"", False))
                else:
                    done.append((gap, token, is_name))
            inside = done
        names = _spellings(inside, defines, predefined)
        if names is None:
            return None
        out |= {(b"<", n) for n in names}
    return [(opener, os.fsdecode(name)) for opener, name in out]


# A file's parse while its stat holds, so a later compile in this process reads only the files
# that changed: path -> (sig, sha256, _include_names()).
_SCANNED = {}
# _pasted_existence_check's answer for a source text and the stat of every file in its set
_PASTE_ANSWERS: dict = {}


def _has_dotdot(path: str) -> bool:
    """True when raw ``path`` contains any '..' segment before normalization."""
    return ".." in path.replace("\\", "/").split("/")


def _chroot_jail_gid() -> int | None:
    """Resolve primary gid of configured chroot user when available, else None."""
    try:
        return pwd.getpwnam(chroot_user()).pw_gid
    except (KeyError, OSError):
        return None


def _chroot_has_access_acl(path_or_fd) -> bool:
    """True when a POSIX extended access ACL is present (or unreadable), failing closed."""
    getxattr = getattr(os, "getxattr", None)
    if getxattr is None:
        return False
    try:
        if isinstance(path_or_fd, int):
            data = getxattr(path_or_fd, "system.posix_acl_access")
        else:
            data = getxattr(path_or_fd, "system.posix_acl_access", follow_symlinks=False)
        return bool(data)
    except OSError as exc:
        if exc.errno in (errno.ENODATA, errno.EOPNOTSUPP, errno.ENOTSUP):
            return False
        return True


def _chroot_mode_allows(st, *, want_dir: bool, check_euid0: bool, jail_gid: int | None) -> bool:
    """True when Linux UID/GID/other permissions let the dropped chroot user read/traverse."""
    if check_euid0 and (st.st_uid != 0 or (st.st_mode & 0o022) != 0):
        return False
    if jail_gid is not None and st.st_gid == jail_gid:
        need = (0o050 if check_euid0 else 0o010) if want_dir else 0o040
        return (st.st_mode & need) == need
    if check_euid0 and jail_gid is None:
        need = 0o055 if want_dir else 0o044
        return (st.st_mode & need) == need
    need = (0o005 if check_euid0 else 0o001) if want_dir else 0o004
    return (st.st_mode & need) == need


def _chroot_path_immutable_chain(path: str, chroot_root: str, *, jail_gid: int | None = None,
                                 _resolve_gid: bool = True) -> bool:
    """True when every directory from chroot_root to dirname(path) is non-symlink (and root-RO as euid 0)."""
    if _has_dotdot(path):
        return False
    root_abs = os.path.normpath(chroot_root)
    rel = os.path.relpath(os.path.dirname(os.path.abspath(path)), os.path.abspath(root_abs))
    if rel == ".." or rel.startswith(".." + os.sep):
        return False
    check_euid0 = os.geteuid() == 0
    if check_euid0 and jail_gid is None and _resolve_gid:
        jail_gid = _chroot_jail_gid()
    cur = root_abs
    parts = [] if rel == "." else [p for p in rel.split(os.sep) if p and p != "."]
    for idx in range(len(parts) + 1):
        if idx > 0:
            cur = os.path.join(cur, parts[idx - 1])
        try:
            st = os.lstat(cur)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False
        if not _chroot_mode_allows(st, want_dir=True, check_euid0=check_euid0, jail_gid=jail_gid):
            return False
        if _chroot_has_access_acl(cur):
            return False
    return True


def _chroot_reads_valid(reads, chroot_root: str | None = None) -> bool:
    """True when cached headers and absent probes stay valid non-symlink paths inside chroot."""
    if reads is None:
        return True
    check_euid0 = os.geteuid() == 0
    jail_gid = _chroot_jail_gid() if check_euid0 else None
    try:
        for p in getattr(reads, "files", ()):
            if chroot_root is not None and not _chroot_path_immutable_chain(
                    p, chroot_root, jail_gid=jail_gid, _resolve_gid=False):
                return False
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                return False
            if not _chroot_mode_allows(st, want_dir=False, check_euid0=check_euid0, jail_gid=jail_gid):
                return False
            if _chroot_has_access_acl(p):
                return False
        for p in getattr(reads, "absent", ()):
            if _has_dotdot(p):
                return False
            if os.path.islink(p):
                return False
            if chroot_root is not None:
                root_abs = os.path.normpath(os.path.abspath(chroot_root))
                parent = os.path.normpath(os.path.abspath(os.path.dirname(p)))
                rel = os.path.relpath(parent, root_abs)
                if rel == ".." or rel.startswith(".." + os.sep):
                    return False
                # Validate deepest existing ancestor dir along the chroot chain.
                anc = parent
                while anc != root_abs and not os.path.lexists(anc):
                    anc = os.path.dirname(anc)
                if not _chroot_path_immutable_chain(
                        os.path.join(anc, "probe"), chroot_root, jail_gid=jail_gid, _resolve_gid=False):
                    return False
    except OSError:
        return False
    return True


def _chroot_cache_root(inc_dirs, *, jailed: bool) -> tuple[bool, str | None]:
    """Return ``(chroot_active, validated_root_or_None)`` only when jailed chroot applies."""
    if not jailed or landlock_abi() >= 1:
        return False, None
    inc = list(inc_dirs)
    if jail_backend(inc) != "chroot":
        return True, None
    root = chroot_dir()
    return True, (root if inc else (root + "-empty"))


def _current_jail_tag(source_path=None) -> str:
    """Cache-distinguishing jail identity for the active NVRTC configuration."""
    return jail_tag(_cuda_include_list()) if _jail_on(source_path) else ""


def _cache_reads_valid(reads, source_path=None, inc_opts=None) -> bool:
    """Validate cached read set against chroot immutability (when active) before content checks."""
    jailed = _jail_on(source_path)
    if jailed:
        inc = (list(inc_opts) if inc_opts is not None
               else (include_dirs(_cuda_include_list()) if landlock_abi() < 1 else []))
        chroot_active, chroot_root = _chroot_cache_root(inc, jailed=True)
        if chroot_active and (chroot_root is None or not _chroot_reads_valid(reads, chroot_root)):
            return False
    return _reads_current(reads)


def _scan_file(path, limit, settled, *, chroot_root=None):
    """A file's [sig, sha256] and its _include_names(), or None when it (or a symlink on its way)
    changed at or after ``limit``: the scan reads after the compile started, so NVRTC read the
    same bytes only if nothing changed since shortly before that."""
    if chroot_root is not None:
        if not _chroot_path_immutable_chain(path, chroot_root):
            return None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            check_euid0 = os.geteuid() == 0
            jail_gid = _chroot_jail_gid() if check_euid0 else None
            if not stat.S_ISREG(st.st_mode):
                return None
            if not _chroot_mode_allows(st, want_dir=False, check_euid0=check_euid0, jail_gid=jail_gid):
                return None
            if _chroot_has_access_acl(fd):
                return None
            with os.fdopen(fd, "rb", closefd=False) as fh:
                data = fh.read()
            sig = identity.stat_sig(os.fstat(fd))
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
        if sig[4] >= limit or not identity.links_settled(path, limit, settled):
            return None
        return [sig, hashlib.sha256(data).hexdigest()], _include_names(data)
    sig = identity.file_sig(path)
    memo = _SCANNED.get(path)
    if memo is None or sig != memo[0]:
        try:
            with open(path, "rb") as fh:
                data = fh.read()
                sig = identity.stat_sig(os.fstat(fh.fileno()))
        except (OSError, ValueError):
            return None
        if sig[4] >= limit:
            return None             # written lately, perhaps while it was read: never kept
        if len(_SCANNED) >= 10_000:
            _SCANNED.clear()
        memo = _SCANNED[path] = (sig, hashlib.sha256(data).hexdigest(), _include_names(data))
    if sig[4] >= limit or not identity.links_settled(path, limit, settled):
        return None
    return [sig, memo[1]], memo[2]


def _dirs_settled(dirs, limit, settled) -> bool:
    """Whether each directory (or, for one that is missing, the first on its way that exists) has
    gained, lost or moved no entry at or after ``limit``, and no symlink on its way moved: a file
    removed, or a directory swapped in, after the compile read it but before the scan looked
    would otherwise look as if it had always been so."""
    checked = set()
    for parent in dirs:
        while parent != os.path.dirname(parent) and not os.path.lexists(parent):
            parent = os.path.dirname(parent)
        if parent in checked:
            continue
        checked.add(parent)
        try:
            if os.stat(parent).st_ctime_ns >= limit:
                return False
        except (OSError, ValueError):
            return False
        if not identity.links_settled(parent, limit, settled):
            return False
    return True


# Past these a scan stops and the reads are unknown: an include that leads back into itself
# through a symlink grows its path, and no kernel reads this many files.
_MAX_PARTS = 256
_MAX_FILES = 20_000


def _include_closure(source, main_dir, search_dirs, started_ns, beside, within=None,
                     chroot_root=None):
    """Every file a compile that started at ``started_ns`` could have read, with what it held:
    each file that an include or __has_include in the source, or in any file found so far,
    resolves to on disk through every place it is searched for (not only the first, and in
    branches the preprocessor may skip, which only adds files), and each place it looked in and
    found no file. A name a macro computes resolves through every definition of that macro in
    the set, until the set stops growing. Returns (files, absent, watch), or None when a name is
    computed in a way the scan cannot follow, or a file changed after the compile started.
    ``watch`` is, for a scan ``beside`` the compile, the directories it looked in, which
    _ReadSet.settled() checks after the build. With ``within`` (a jailed compile's directories)
    a place outside them makes the reads unknown, so the scan reads nothing the compile could
    not. ``used_main`` says whether a quoted name was looked for in ``main_dir``."""
    limit = started_ns - identity.RACY_NS
    files, absent, settled = {}, set(), set()
    defines, computed, looked, conditions = {}, [], set(), []
    # one file under several names with no symlink on the way ("./p.h", "d/../d/p.h") is read
    # once: its includes resolve from its directory, the same real one under every name
    real, real_dirs = {}, {}
    dirs = set()                    # every directory between a search place and what it looked for
    norm_within = (
        [os.path.normpath(d).rstrip(os.sep) + os.sep for d in within]
        if within is not None else None
    )
    real_within = (
        [os.path.realpath(d).rstrip(os.sep) + os.sep for d in within]
        if within is not None else None
    )
    todo = [(source.encode(), main_dir)]

    used_main = []

    def look(opener, name, where):
        if opener == b'"' and where == main_dir:
            used_main.append(True)
        if chroot_root and ".." in name.replace("\\", os.sep).split(os.sep):
            return False
        if os.path.isabs(name):
            if chroot_root:
                rel_raw = name.lstrip(os.sep)
                mapped = os.path.join(chroot_root, rel_raw)
                if mapped.count(os.sep) > _MAX_PARTS:
                    return False
                steps = rel_raw.split(os.sep)[:-1]
                for i in range(len(steps) + 1):
                    dirs.add(os.path.join(chroot_root, *steps[:i]))
                cands = [mapped]
                dirs.add(os.path.dirname(mapped))
            else:
                cands = [name]
                dirs.add(os.path.dirname(name))
        else:
            places = ([where] if opener == b'"' else []) + search_dirs
            cands = [os.path.join(p, name) for p in places]
            steps = name.split(os.sep)[:-1]
            for p in places:
                dirs.update(os.path.join(p, *steps[:i]) for i in range(len(steps) + 1))
        for cand in cands:
            if cand.count(os.sep) > _MAX_PARTS or len(files) >= _MAX_FILES:
                return False
            if norm_within is not None:
                norm_cand = os.path.normpath(cand)
                real_cand = os.path.realpath(cand)
                if not any(norm_cand.startswith(d) for d in norm_within):
                    return False    # a jailed compile cannot read there, so neither may the scan
                if not any(real_cand.startswith(d) for d in real_within):
                    return False    # never follow symlinks escaping the jail
                if chroot_root is not None and (
                        os.path.relpath(real_cand, os.path.realpath(chroot_root))
                        != os.path.relpath(norm_cand, os.path.normpath(chroot_root))):
                    return False    # never resolve symlinks inside chroot using host semantics
            if not os.path.isfile(cand):
                absent.add(cand)                # a file created there would be found first
            elif cand not in files:
                todo.append((None, cand))
        return True

    while todo:
        while todo:
            text, where = todo.pop()
            if text is None:                    # a file of the set: where is its path
                if where in files:
                    continue
                home = os.path.dirname(where)
                if home not in real_dirs:
                    # through a symlink a name's includes resolve along that name's own path,
                    # which a retarget can change, so only a path with no symlink shares a key
                    physical = os.path.realpath(home)
                    real_dirs[home] = physical if physical == os.path.normpath(home) else home
                key = (real_dirs[home], os.path.basename(where))
                if key in real:                 # read already: record this name for its links
                    entry = real[key]
                    if identity.file_sig(where) != entry[0] or \
                            not identity.links_settled(where, limit, settled):
                        return None
                    files[where] = entry
                    continue
                scanned = _scan_file(where, limit, settled, chroot_root=chroot_root)
                if scanned is None:
                    return None
                files[where], found = scanned
                real[key] = files[where]
                where = home
            else:
                found = _include_names(text)
            if found is None:
                return None
            names, defs, used = found
            conditions += used
            for macro, params, body in defs:
                defines.setdefault(macro, []).append((params, body))
            for opener, name in names:
                if opener is None:
                    computed.append((name, where))
                elif not look(opener, name, where):
                    return None
        # a file a computed name led to may define that macro again, and one queued may define
        # it first, so resolve until no new file turns up, against every definition seen
        pending = False
        for (macro, arg), where in computed:
            names = _expansions(macro, arg, defines)
            if names is None:
                return None
            if names is _PENDING:
                pending = True
                continue
            for opener, name in names:
                if (opener, name, where) not in looked:
                    looked.add((opener, name, where))
                    if not look(opener, name, where):
                        return None
        if pending and not todo:
            return None                 # a computed name whose macro no file of the set defines
    # the answer depends only on the text and the files, so a rescan of unchanged files reuses it
    key = (hashlib.sha256(source.encode()).digest(),
           tuple(sorted((path, entry[0]) for path, entry in files.items())))
    pasted = _PASTE_ANSWERS.get(key)
    if pasted is None:
        pasted = _pasted_existence_check(conditions, defines)
        if len(_PASTE_ANSWERS) >= 64:
            _PASTE_ANSWERS.clear()
        _PASTE_ANSWERS[key] = pasted
    if pasted:
        return None
    return files, absent, (sorted(dirs), limit) if beside else None, bool(used_main)


def _scanned_reads(source, source_path, started_ns, main_dir=None, within=None, chroot_root=None):
    """The read set of a build of ``source_path`` (None: a source string) that started at
    ``started_ns``: what its includes resolve to through every level, beside the file, in the
    working directory for a string or a name scrubbed to submitted.cu, and in the toolkit; None
    when that cannot be known. With ``chroot_root`` (Backend B), paths are mapped under that
    static chroot directory. With ``main_dir`` (where a pre-step build puts its copy) the scan
    comes before that build; without, it runs beside NVRTC."""
    cwd = here = None
    if source_path is None:
        if chroot_root:
            # Chroot jail always executes chdir("/") inside chroot_root regardless of parent cwd.
            here = chroot_root
            cwd = None
        else:
            # a string compiles as kernel.cu, a bare name, so a quoted include is looked for in the
            # working directory
            here = cwd = _cwd()
        if here is None:
            return None
        search_dirs = []
    else:
        if main_dir is None:
            here = _main_dir(source_path)
            if here is None:
                return None
            if not os.path.isabs(_scrub_container_path(os.path.abspath(source_path))):
                cwd = here
        search_dirs = [os.path.dirname(os.path.abspath(source_path))]
    inc_dirs = include_dirs(_cuda_include_list())
    if chroot_root:
        mapped_inc = []
        for d in inc_dirs:
            raw = d if os.path.isabs(d) else "/" + d
            norm = raw if _has_dotdot(d) else os.path.normpath(raw)
            mapped_inc.append(chroot_root if norm == "/" else os.path.join(chroot_root, norm.lstrip("/")))
        inc_dirs = mapped_inc
    search_dirs += inc_dirs
    closure = _include_closure(source, main_dir or here, search_dirs, started_ns, within=within,
                               beside=main_dir is None, chroot_root=chroot_root)
    if closure is None:
        return None
    files, absent, watch, used_main = closure
    if source_path is None and not used_main:
        cwd = None                  # a string with no quoted include is the same in any directory
    return _ReadSet.capture(files, absent, cwd=cwd, watch=watch)


def _jail_on(source_path) -> bool:
    """A source string (a payload's kernel_source) compiles jailed, on Modal too, unless
    KBOX_NVRTC_INCLUDE_JAIL=off (include_jail.jail_required); the caller's own file keeps its
    sibling includes."""
    return not source_path and jail_required()


def _compile_in_jail(src: bytes, filename: str, opts, func_name) -> dict:
    """compile_jailed, its refusals in a caller's words. The child takes the warm server's
    per-compile limits (``limited=True``: no core file, 600 CPU seconds, 8 GiB of address space past
    the loaded NVRTC, no new process, the option allowlist), as KernelScope's compile with another
    CUDA release does. Its -I options are the toolkit's, which _request builds itself and the jail
    reads (``trusted_includes``). A compile stopped with its call (include_jail.STOP, a person's call
    at its ceiling) is the call's preemption, which the batch evaluator passes up and a yielding
    batch re-runs, never one item's error."""
    try:
        return compile_jailed(src, filename, opts, limited=True, trusted_includes=True)
    except CompileStopped as exc:
        from ._worker_ipc import WorkerPreemptedError
        raise WorkerPreemptedError(f"the compile of {func_name} was stopped: {exc}") from exc
    except JailUnavailable as exc:
        raise RuntimeError(
            f"Compile error in {func_name}: refused: a kernel_source "
            f"string compiles in an include jail, under per-compile limits, on "
            f"a local server, and this host cannot jail or limit it ({exc}). "
            f"Operator: Linux 5.13+ with the landlock LSM enabled, or a "
            f"pre-staged static RO chroot ({CHROOT_DIR_ENV} + {CHROOT_USER_ENV}), "
            f"and seccomp filters with /proc mounted; or {JAIL_ENV}=off to "
            f"compile unjailed (a kernel_source can then read any file "
            f"the server's user can read, so a local network server then "
            f"takes no source string from any caller). Without these, compile "
            f"the cubin yourself and send it (docs/local.md#pass-a-cubin-to-kernelbox).") from exc


def nvrtc_compile(source, func_name, defines=None, source_path=None,
                  target_arch: str | None = None, *, math_flags=None,
                  _want_ptx=False):
    """Compile to (code, is_cubin); _want_ptx adds the readable PTX or None. ``math_flags``
    are the effective math switches (None: fast math, the product default)."""
    # System NVRTC must load before cuda-python adopts a compiler.
    from kerneltools.cuda_toolchain import ensure_nvrtc
    ensure_nvrtc()
    from cuda.bindings import nvrtc
    arch = normalize_sm_arch(target_arch) if target_arch else _get_sm_arch()
    filename, header, opts = _request(defines, source_path, arch, math_flags)
    jailed = _jail_on(source_path)
    src = (header + source).encode("utf-8")
    opts = [o.encode() for o in opts]

    by = _COMPILED_BY.get()

    def build():
        if not jailed:
            got = _compile_in_process(nvrtc, src, filename, opts)
            if by is not None:
                by.append(compiled_nvrtc_identity())
            return got
        out = _compile_in_jail(src, filename, opts, func_name)
        files = out.get("nvrtc")
        ident = identity_of_files(files) if files else None
        if ident is not None:
            _JAILED_NVRTC[:] = [files[0][0], files[1][0]]
        if by is not None:
            by.append(ident)
        return (out["rc"], out["log"].rstrip("\0"), out["code"], out["is_cubin"], out["ptx"])

    if _READS.get() is not None:
        # A caller that caches or gates on this build learns every file it could read (KB-1),
        # from a scan of its includes that runs while NVRTC compiles (which releases the GIL).
        # A source string is scanned too: the jail bounds where it may read, not what is there.
        started_ns = time.time_ns()
        scan_chroot = None
        scan_within = None
        do_scan = True
        if jailed:
            raw_inc = include_dirs(opts)
            if landlock_abi() < 1:
                if jail_backend(raw_inc) == "chroot":
                    root = chroot_dir()
                    scan_chroot = root if raw_inc else (root + "-empty")
                    scan_within = [scan_chroot]
                else:
                    # Unvalidated chroot or no jail backend: never scan from privileged parent.
                    do_scan = False
            else:
                scan_within = [os.path.abspath(d) for d in raw_inc]
        if do_scan:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                scan = pool.submit(_scanned_reads, header + source, source_path, started_ns,
                                   within=scan_within, chroot_root=scan_chroot)
                rc, full_log, code, is_cubin, ptx_text = build()
                reads = scan.result()
        else:
            rc, full_log, code, is_cubin, ptx_text = build()
            reads = None
        if reads is not None:
            reads.settle_later()
        _report_reads(reads)
    else:
        rc, full_log, code, is_cubin, ptx_text = build()
    if rc != 0:
        # The log's end holds the first error and its caret.
        from ._gpu_verification import _MAX_TRACEBACK_BYTES
        log_str = _truncate_nvrtc_log(full_log, _MAX_TRACEBACK_BYTES)
        hint = (f"\n{_INF_NAN_HINT}"
                if any(w in full_log for w in _INF_NAN_UNDEFINED) else "")
        if jailed and "cannot open source file" in full_log:
            hint += f"\nThe include jail refused a file: {JAIL_HINT}"
        err = RuntimeError(f"Compile error in {func_name}:\n{log_str}{hint}")
        err.nvrtc_status = int(rc)
        raise err
    if _want_ptx:
        return code, is_cubin, ptx_text
    return code, is_cubin


def _request(defines, source_path, arch, math_flags):
    """What NVRTC is handed besides the text: (file name, define header, options)."""
    filename = (_scrub_container_path(os.path.abspath(source_path))
                if source_path else "kernel.cu")
    header = _make_define_header(defines)
    if header:
        # Line numbers restart after the defines, so errors map to the source.
        header += f'#line 1 "{filename}"\n'
    opts = [f"--gpu-architecture={arch}", "--generate-line-info", *_math_opts(math_flags)]
    if _NVRTC_DEBUG:
        opts.append("--device-debug")
    if source_path:
        # The scrubbed filename cannot locate the caller's sibling headers.
        opts.append(f"-I{os.path.dirname(os.path.abspath(source_path))}")
    else:
        # Suppress EDG's quoted source lines on submitted kernel_source strings so errors inside
        # toolkit headers (or unjailed host files) never quote header/file text back.
        opts.append("--brief-diagnostics=true")
    opts.extend(_cuda_include_list())
    return filename, header, opts


def _request_parts(source, func_name, defines, source_path, arch, math_flags):
    """Everything a compile's bytes depend on besides the NVRTC that runs it and the files it
    reads, which its read set holds: the exact options, the file's name and its place (where
    includes are searched, and the working directory for a name scrubbed to submitted.cu), the
    include jail and the text, as a tuple the memory cache keys on (with the NVRTC's identity)."""
    filename, header, opts = _request(defines, source_path, arch, math_flags)
    place = (os.path.abspath(source_path) + "\0" + (_main_dir(source_path) or "")
             if source_path else "")
    # A wider, unjailed compile must never answer a jailed request.
    jail = jail_tag(_cuda_include_list()) if _jail_on(source_path) else ""
    return (tuple(opts), filename, place, jail, func_name, header + source)


def _request_key(nvrtc, parts) -> str:
    """The disk store's key: the NVRTC that compiles, by content, and _request_parts."""
    opts, filename, place, jail, func_name, text = parts
    return json.dumps({"nvrtc": nvrtc, "opts": list(opts), "file": filename, "place": place,
                       "jail": jail, "func": func_name,
                       "text": hashlib.sha256(text.encode()).hexdigest()}, sort_keys=True)


def _nvrtc_compile_with_ptx(source, func_name, defines=None,
                            source_path=None,
                            target_arch: str | None = None, *, math_flags=None
                            ) -> tuple[bytes, bool, str | None]:
    return nvrtc_compile(
        source, func_name, defines=defines, source_path=source_path,
        target_arch=target_arch, math_flags=math_flags, _want_ptx=True)


_DISK_CACHE_OFF = frozenset({"", "0", "off", "none", "disabled"})


def _disk_cache_dir() -> str | None:
    """The cross-process cache dir (``KBOX_NVRTC_DISK_CACHE`` moves or disables it). None for a
    request that keeps nothing (rsi_core.serve_mode.keep_nothing): its source must not reach a
    disk."""
    from rsi_core import serve_mode
    if serve_mode.keep_nothing():
        return None
    value = os.environ.get("KBOX_NVRTC_DISK_CACHE")
    if value is None:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache")
        return os.path.join(base, "kernelbox", "nvrtc")
    return None if value.strip().lower() in _DISK_CACHE_OFF else value


_STORES: dict = {}                  # cache dir -> identity.Store


def _disk_store(purging: bool = False):
    """The disk cache, or None. An entry is NVRTC's output for one request key, held to the
    files the compile read; NVRTC itself is in the key, so the store needs no code identity.
    Entries from before this store (``*.v5.json`` beside it) are orphaned. A purge reaches it
    from a request that keeps nothing too."""
    if purging:
        # a request's keep-nothing mark only stops writes; an ephemeral process wrote none
        from rsi_core import serve_mode
        with serve_mode.request_scope(False):
            where = _disk_cache_dir()
    else:
        where = _disk_cache_dir()
    if where is None:
        return None
    store = _STORES.get(where)
    if store is None:
        root = os.path.join(where, "store")
        _drop_untagged(root)
        store = _STORES[where] = identity.Store(root, code=False)
    return store


def _drop_untagged(root: str) -> None:
    """Delete the entries of a store written before compiles were tagged, which a purge could
    not find (purge_cached): a store with entries and no tag index. It writes nothing, since a
    directory made beside a compile would unsettle the compile's read set. A process still
    running older code can write more."""
    if os.path.isdir(os.path.join(root, "_tags")):
        return
    try:
        names = os.listdir(root)
    except OSError:
        return
    import shutil
    for name in names:
        if len(name) == 64 and all(c in "0123456789abcdef" for c in name):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def _after_builds_done():
    """Wait for the disk writes started so far, so a read of the disk sees them."""
    for store in list(_STORES.values()):
        store.flush()


# a memory-cache key -> the tags its entry was made from, so purge_cached can find it
_MEM_TAGS: dict = {}


def _tags(source, binary) -> list:
    """What a cached compile was made from, by content: the sha256 of the source's bytes and
    of the binary NVRTC made."""
    text = source.encode("utf-8", "surrogateescape") if isinstance(source, str) else bytes(source)
    return [f"source:{hashlib.sha256(text).hexdigest()}",
            f"binary:{hashlib.sha256(bytes(binary)).hexdigest()}"]


def _remember(key, value, tags) -> None:
    _cache_put(key, value)
    if key in _compile_cache:
        _MEM_TAGS[key] = tags
        if len(_MEM_TAGS) > 2 * len(_compile_cache) + 16:
            for k in [k for k in _MEM_TAGS if k not in _compile_cache]:
                del _MEM_TAGS[k]


def purge_cached(*, source_sha256s=(), binary_sha256s=()) -> int:
    """Drop every cached compile, in memory and on disk, made from a source or making a binary
    with one of these sha256s (a deleted kernel's versions); returns how many entries went."""
    wanted = {f"source:{h}" for h in source_sha256s} | {f"binary:{h}" for h in binary_sha256s}

    def from_memory() -> int:
        n = 0
        for key, tags in list(_MEM_TAGS.items()):
            if wanted.intersection(tags):
                n += _compile_cache.pop(key, None) is not None
                _MEM_TAGS.pop(key, None)
        return n
    gone = from_memory()
    store = _disk_store(purging=True)
    if store is not None:
        gone += sum(store.purge(t) for t in sorted(wanted))
    # a compile that finished while the disk was purged left its answer in memory
    return gone + from_memory()


def _payload(value):
    """(binary, is_cubin) from a stored entry, or None for anything else."""
    try:
        return base64.b64decode(value["binary"], validate=True), bool(value["is_cubin"])
    except (TypeError, KeyError, ValueError):
        return None


def _compile_to_cubin(source, func_name, defines=None, source_path=None,
                      target_arch: str | None = None, *, math_flags=None):
    """Compile CUDA source via NVRTC -> (cubin_bytes, is_cubin); ``math_flags`` as in
    :func:`nvrtc_compile` (None: fast math). The headers a build read are rechecked on every
    hit (KB-1)."""
    arch = normalize_sm_arch(target_arch) if target_arch else _get_sm_arch()
    math_flags = _math_opts(math_flags)
    parts = _request_parts(source, func_name, defines, source_path, arch, math_flags)
    jailed = _jail_on(source_path)
    ident = _lookup_identity(jailed)
    chroot_active = False
    chroot_root_cur = None
    if jailed:
        inc = include_dirs(parts[0])
        chroot_active, chroot_root_cur = _chroot_cache_root(inc, jailed=True)
        if chroot_active and chroot_root_cur is None:
            ident = None
    store = _disk_store()
    if ident is not None:
        cached = _compile_cache.get((ident, parts))
        if (cached is not None
                and (not chroot_active or _chroot_reads_valid(cached[2], chroot_root_cur))
                and _reads_current(cached[2])):
            _compile_cache.move_to_end((ident, parts))
            _report_reads(cached[2])
            return cached[:2]
        chroot_reads_check = (
            (lambda r: _chroot_reads_valid(r, chroot_root_cur))
            if chroot_active else None
        )
        hit = (
            store.entry(_request_key(ident, parts), reads_ok=chroot_reads_check)
            if store is not None else None
        )
        found = _payload(hit[0]) if hit is not None else None
        if found is not None:
            tags = _tags(source, found[0])
            store.tag(_request_key(ident, parts), tags)   # an entry stored before tags were
            _remember((ident, parts), (*found, hit[1]), tags)
            _report_reads(hit[1])
            return found

    with _reads_of_builds() as sink, _compilers_of_builds() as compilers:
        result = nvrtc_compile(
            source, func_name, defines, source_path=source_path,
            target_arch=arch, math_flags=math_flags)
    reads = _merged_reads(sink)
    _report_reads(reads)
    # stored under the compiler that made it, which a later lookup names
    ran = compilers[0] if len(compilers) == 1 else None
    if reads is None or ran is None:
        return result              # what it read, or what read it, is unknown: no reuse
    tags = _tags(source, result[0])
    _remember((ran, parts), (result[0], result[1], reads), tags)
    if store is not None:
        # written once the build's own check has passed
        store.put(_request_key(ran, parts), reads,
                  {"binary": base64.b64encode(bytes(result[0])).decode(),
                   "is_cubin": bool(result[1])}, tags=tags)
    return result


def _ptx_to_cubin_via_ptxas(ptx_bytes, target_arch: str | None = None):
    """PTX -> cubin with the toolkit's ptxas, or None. The raw-PTX fallback makes the driver's
    JIT the compiler, which may predate the pin and refuse newer PTX."""
    import shutil, subprocess
    from rsi_core import toolkit
    # Under an epoch a missing or failing ptxas, or an arch this host cannot name, is refused
    # (ValueError), never left to the driver's JIT, which is another compiler.
    def ambient():
        cand = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "ptxas")
        return shutil.which("ptxas") or (cand if os.path.isfile(cand) else None)
    ptxas = toolkit.resolve("ptxas", ambient)       # under an epoch the root's alone
    if ptxas is None:
        return None
    try:
        arch = normalize_sm_arch(target_arch) if target_arch else _get_sm_arch()
    except Exception as exc:
        if toolkit.EPOCH is not None:
            raise ValueError(f"toolkit epoch {toolkit.EPOCH} assembles PTX with its own ptxas, which "
                             f"needs the target arch, and this host cannot name it ({exc}); pass "
                             "target_arch or set KBOX_NVRTC_TARGET_ARCH") from None
        return None
    with tempfile.TemporaryDirectory(prefix="kbox_ptxas_") as td:
        src = os.path.join(td, "in.ptx")
        out = os.path.join(td, "out.cubin")
        with open(src, "wb") as f:
            f.write(ptx_bytes)
        proc = subprocess.run([ptxas, f"-arch={arch}", src, "-o", out],
                              capture_output=True)
        if proc.returncode != 0 or not os.path.isfile(out):
            if toolkit.EPOCH is not None:
                raise ValueError(f"{ptxas} refused the PTX for {arch}: "
                                 f"{proc.stderr.decode(errors='replace').strip()[-2000:]}")
            return None
        with open(out, "rb") as f:
            return f.read()

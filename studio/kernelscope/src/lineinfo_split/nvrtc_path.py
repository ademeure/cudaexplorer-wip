"""KernelScope's NVRTC compile path: which sources may take it, the options it passes, and the warm
compiler that runs it.

A build chooses its compiler: ``nvcc`` always uses nvcc; ``auto`` uses NVRTC for an eligible source
and nvcc for everything else, including a source NVRTC fails on, so ``auto`` never changes whether a
build succeeds; ``nvrtc`` uses NVRTC and refuses an ineligible source in one sentence. A source is
eligible when it is one file, includes nothing (no ``#include`` of any header, toolkit headers too:
``include_guard.directives``), has no host code, and every flag has an NVRTC spelling.

NVRTC runs in kerneltools' warm fork server (``kerneltools.nvrtc_compile``, which KernelBox's NVRTC
code shares), started on the first compile and reached over a Unix socket. Each compile there runs
in its own forked child, Landlocked so it can read no file at all, so a source that slipped past the
include check still reads nothing.

A source's choice comes from where it lives (:func:`choice_for`): under the serve's work dir
(:func:`serve_root`), the kernel's build record (``<workdir>/<name>/launch_spec.json``, field
``build.compiler``) decides, ``auto`` when it names none, so every compile of a kernel (both build
phases, the background proof thread, inline SASS) uses the kernel's choice with no plumbing. Any
other source compiles with nvcc, so the CLI and the engines keep their behaviour, unless
:func:`using` names a choice for the whole process. Inline SASS's rewrite of a kernel uses
``__typeof__``, which NVRTC lacks, so a kernel with ``__sass__`` blocks builds with nvcc under
``auto`` and is refused under ``nvrtc``; the inline SASS op's own compiles (inside :func:`derived`)
take ``nvrtc`` as ``auto``, so a patch never fails on the choice.

A request that keeps nothing (``rsi_core.serve_mode.keep_nothing``, a visitor's compile-only build) starts
no server, because a server outlives the request, but it compiles through one that is already running: the channel
its process holds, or the server the serve started. With none running, ``auto`` uses nvcc and ``nvrtc`` refuses
(kerneltools.nvrtc_compile.server says why).
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import shlex
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

CHOICES = ("auto", "nvcc", "nvrtc")
#: what a build compiles with when nothing chose
DEFAULT_CHOICE = "auto"
#: the operator switch: "off" means no NVRTC on this server ("auto" then always uses nvcc)
ENV_VAR = "KSCOPE_NVRTC"
#: one line for the page and the help text
CHOICE_HELP = {
    "auto": "NVRTC when the file includes nothing and has no host code, else nvcc",
    "nvcc": "always nvcc",
    "nvrtc": "always NVRTC; a file with includes or host code is refused",
}

#: the build record's field naming the release of the first compile (rsi_core.toolkit.FRONTENDS);
#: a record without it compiles with toolkit.RELEASE, as every build did before the field existed
RELEASE_FIELD = "cuda"

_choice: Optional[str] = None
_release: Optional[str] = None      # using()'s release, for the whole process
_root: Optional[str] = None
# the kernel dir this process compiles for: the op's own (op_kernel) or the build begun last
_kernel: Optional[str] = None
_tls = threading.local()
# a build's choice and release, read once when it starts (begin_build), by kernel dir: every compile
# of that build in this process (phase B's thread too) uses them, whatever the record says meanwhile
_pins: Dict[str, Tuple[str, str]] = {}
_records: Dict[str, Tuple[tuple, Tuple[str, str]]] = {}
_records_lock = threading.Lock()


def serve_root(workdir: Optional[str]) -> None:
    """The serve's work dir: a source under ``<workdir>/<name>/`` compiles with that kernel's choice."""
    global _root
    _root = os.path.abspath(workdir) if workdir else None


def choice_for(src_path: str) -> str:
    """The compiler choice for ``src_path``: :func:`using`'s, else its kernel's build record under
    the serve's work dir (``auto`` when the record names none), else ``nvcc``. Inside
    :func:`derived`, ``nvrtc`` reads as ``auto``."""
    if _choice is not None:
        return _choice
    kdir = _kernel_dir(src_path)
    if kdir is None:
        return "nvcc"
    choice, release = _kernel_choice(kdir)
    if choice == "auto" and release != _pinned_release():
        return "nvcc"                   # auto is defined on the pinned release alone (release_error)
    return "auto" if choice == "nvrtc" and getattr(_tls, "derived", False) else choice


def _pinned_release() -> str:
    from rsi_core import toolkit
    return toolkit.RELEASE


def _kernel_choice(kdir: str) -> Tuple[str, str]:
    """(choice, release) of the kernel at ``kdir``: its running build's pin, else its record's."""
    with _records_lock:
        pinned = _pins.get(kdir)
    return pinned or _recorded(os.path.join(kdir, "launch_spec.json"))


def begin_build(src_path: str) -> str:
    """A build of ``src_path``'s kernel starts: read its choice and release from the record now and
    hold them for every compile of the kernel in this process until the next build starts, so a choice
    changed mid-build never splits one build (or its memo key) between two compilers."""
    global _kernel
    _begin_notes(src_path)
    kdir = _kernel_dir(src_path)
    if kdir is not None:
        _kernel = kdir
    if _choice is not None:
        return _choice
    if kdir is None:
        return "nvcc"
    pinned = _recorded(os.path.join(kdir, "launch_spec.json"))
    with _records_lock:
        _pins[kdir] = pinned
    return "nvcc" if pinned[0] == "auto" and pinned[1] != _pinned_release() else pinned[0]


def op_kernel(kdir: Optional[str]) -> None:
    """The op this process starts works on the kernel at ``kdir``, so a compile it runs outside a
    build (the CUDA trace, a ktime probe) uses that kernel's release. An op that names no kernel
    (None) changes nothing, so a build's phase B thread still running in this lane's worker keeps its
    kernel's release."""
    global _kernel
    if kdir is not None:
        _kernel = kdir


def active_release() -> str:
    """The release of the first compile in this process now (rsi_core.toolkit.FRONTENDS): using()'s,
    else that of the kernel the op or the build begun last works on, else toolkit.RELEASE. The
    compile tools (nvtools.tool_path) and every key that names them follow it."""
    from rsi_core import toolkit
    if _release is not None:
        return _release
    if _choice is None and _kernel is not None:
        return _kernel_choice(_kernel)[1]
    return toolkit.RELEASE


def channel_for_child() -> Optional[Tuple[int, str]]:
    """This serve's NVRTC channel (descriptor, socket path) for a child it starts with exec, which
    passes them to :func:`adopt_channel`; None when it holds none (kerneltools.nvrtc_compile)."""
    from kerneltools.nvrtc_compile import held_channel
    return held_channel()


def adopt_channel(fd: int, sock_path: str) -> None:
    """In such a child: compile over the parent's channel, whose server it names as the parent does.
    Only a person's serve holds a channel (it may not make a Unix socket), and its tree hands
    descriptors over by rsi_core.fdpull, so the child does too from its first connection: while the
    server was still warming and had written no ready line, the child guessed the old socket send,
    which another person can make the kernel refuse."""
    from kerneltools.nvrtc_compile import adopt_channel as adopt
    from rsi_core import fdpull
    fdpull.use()
    adopt(fd, sock_path)


@contextlib.contextmanager
def served(workdir: Optional[str]):
    """Inside the block, compile as a serve over ``workdir`` does (:func:`serve_root`): a process that
    builds into a serve's work dir without being one, such as the starting install's child, then keys
    its build memo on the compiler the serve's own rebuild of the same text uses."""
    global _root
    before = _root
    serve_root(workdir)
    try:
        yield
    finally:
        _root = before


def _kernel_dir(src_path: str) -> Optional[str]:
    """``<workdir>/<name>`` for a source under the serve's work dir, else None."""
    if _root is None:
        return None
    for p in (os.path.abspath(src_path), os.path.realpath(src_path)):
        rel = os.path.relpath(p, _root)
        if rel != os.pardir and not rel.startswith(os.pardir + os.sep) and os.sep in rel:
            return os.path.join(_root, rel.split(os.sep, 1)[0])
    return None


@contextlib.contextmanager
def derived():
    """On this thread, compile a tool's own rewrite of a kernel: its kernel's ``nvrtc`` reads as
    ``auto``, so the rewrite falls back to nvcc rather than being refused."""
    before = getattr(_tls, "derived", False)
    _tls.derived = True
    try:
        yield
    finally:
        _tls.derived = before


def _recorded(path: str) -> Tuple[str, str]:
    """``(build.compiler, build.cuda)`` of one build record, cached by its stat: ``auto`` and
    toolkit.RELEASE when absent, and ``nvcc`` for a record that cannot be read (the build itself
    refuses such a record). A release that is no string is kept as its text, so the compile refuses it
    by name (rsi_core.toolkit.frontend_root) rather than quietly using another."""
    from rsi_core import toolkit
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return DEFAULT_CHOICE, toolkit.RELEASE
    except OSError:
        return "nvcc", toolkit.RELEASE
    from .statkey import from_stat
    stamp = from_stat(st)
    with _records_lock:
        hit = _records.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        with open(path) as fh:
            build = (json.load(fh) or {}).get("build") or {}
        choice = build.get("compiler") or DEFAULT_CHOICE
        release = build.get(RELEASE_FIELD) or toolkit.RELEASE
    except (OSError, ValueError, AttributeError):
        return "nvcc", toolkit.RELEASE
    pair = (choice if choice in CHOICES else "nvcc", str(release))
    with _records_lock:
        _records[path] = (stamp, pair)
    return pair


def recorded_build(kdir: str) -> Tuple[str, str]:
    """``(compiler, release)`` the build record of the kernel at ``kdir`` names (:func:`_recorded`)."""
    return _recorded(os.path.join(kdir, "launch_spec.json"))


def _recorded_choice(path: str) -> str:
    """``build.compiler`` of one build record (:func:`_recorded`)."""
    return _recorded(path)[0]


@contextlib.contextmanager
def using(choice: Optional[str], release: Optional[str] = None):
    """Compile every source with ``choice`` (one of :data:`CHOICES`; None keeps the current one) and
    ``release`` (None: toolkit.RELEASE while a choice is named) inside the block, whatever its
    kernel's record says."""
    global _choice, _release
    if choice is not None and choice not in CHOICES:
        raise ValueError(f"compiler must be one of {', '.join(CHOICES)}, got {choice!r}")
    before = _choice, _release
    if choice is not None:
        _choice, _release = choice, release
    try:
        yield
    finally:
        _choice, _release = before


def choice_error(value) -> Optional[str]:
    """Why ``value`` is not a compiler choice, or None."""
    if value is None or value in CHOICES:
        return None
    return f"compiler must be one of {', '.join(repr(c) for c in CHOICES)}, got {value!r}"


def compiler_label(choice: Optional[str], release: str) -> str:
    """The compiler as a person reads it, as the page's picker labels it: ``NVCC 13.0``, ``NVRTC 13.0``,
    ``CUDA 13.5`` (the default, auto)."""
    name = {"nvrtc": "NVRTC", "auto": "CUDA"}.get(choice or "auto", "NVCC")
    return f"{name} {release}"


def release_error(value, choice=None) -> Optional[str]:
    """Why ``value`` may not be a build's ``cuda`` release with compiler ``choice``, or None: it must
    be one of rsi_core.toolkit.frontend_releases(), and only toolkit.RELEASE may build under ``auto``,
    whose NVRTC eligibility tables were measured on that release alone."""
    from rsi_core import toolkit
    if value is None or value == toolkit.RELEASE:
        return None
    offered = toolkit.frontend_releases()
    if value not in offered:
        return f"cuda must be one of {', '.join(repr(r) for r in offered)}, got {value!r}"
    if choice in (None, "auto"):
        return (f"CUDA {value} needs the compiler named: pick nvcc or nvrtc, because auto "
                f"is defined for CUDA {toolkit.RELEASE} only")
    return None


# --- eligibility and options --------------------------------------------------------------------

@dataclass
class Plan:
    """An eligible compile: the source bytes, the name NVRTC records in the line table (the path
    nvcc would have been given, so lineinfo names the same file) and NVRTC's options."""
    src: bytes
    filename: str
    opts: List[str]


# a file probe under any spelling, an alias's included (``#define H __has_include``): nvcc's probe
# reads the file system, a jailed NVRTC's finds nothing, so the two would compile different code
_FILE_PROBE = re.compile(r"(?<![A-Za-z0-9_])__has_(?:include_next|include|embed)(?![A-Za-z0-9_])")

# The macros a preprocessor conditional may test on this path: nvcc's device pass predefines about
# 2,600 (gcc's own, glibc's and libstdc++'s through the cuda_runtime.h it force-includes), NVRTC
# about 260, so a test of any other name can pick a different branch under each with neither
# failing. These are the CUDA and C++ ones measured defined, with equal values, by both (CUDA 13.4,
# sm_100a; __cpp_unicode_characters differs). A name the file itself defines or undefines, or the
# build's -D/-U passes, is the same under both too.
_BOTH_DEFINE = frozenset({
    "__CUDA_ARCH__", "__CUDA_ARCH_SPECIFIC__", "__CUDA_ARCH_FAMILY_SPECIFIC__", "__CUDA_ARCH_LIST__",
    "__CUDA_ARCH_HAS_FEATURE__", "__CUDA_HAS_ARCH_SPECIFIC", "__CUDA_HAS_ARCH_FAMILY_SPECIFIC",
    "__CUDACC__", "__CUDACC_VER__", "__CUDACC_VER_MAJOR__", "__CUDACC_VER_MINOR__",
    "__CUDACC_VER_BUILD__", "__CUDA_API_VER_MAJOR__", "__CUDA_API_VER_MINOR__",
    "__CUDACC_DEVICE_ATOMIC_BUILTINS__", "__NVCC_DIAG_PRAGMA_SUPPORT__", "CUDART_VERSION",
    "__cplusplus", "__LP64__", "__STDC__", "__STDC_HOSTED__",
    "__cpp_aggregate_bases", "__cpp_aggregate_nsdmi", "__cpp_alias_templates", "__cpp_aligned_new",
    "__cpp_attributes", "__cpp_binary_literals", "__cpp_capture_star_this", "__cpp_constexpr",
    "__cpp_decltype", "__cpp_decltype_auto", "__cpp_deduction_guides",
    "__cpp_delegating_constructors", "__cpp_digit_separators", "__cpp_enumerator_attributes",
    "__cpp_exceptions", "__cpp_fold_expressions", "__cpp_generic_lambdas",
    "__cpp_guaranteed_copy_elision", "__cpp_hex_float", "__cpp_if_constexpr",
    "__cpp_inheriting_constructors", "__cpp_init_captures", "__cpp_initializer_lists",
    "__cpp_inline_variables", "__cpp_lambdas", "__cpp_namespace_attributes",
    "__cpp_nested_namespace_definitions", "__cpp_noexcept_function_type",
    "__cpp_nontype_template_args", "__cpp_nontype_template_parameter_auto", "__cpp_nsdmi",
    "__cpp_range_based_for", "__cpp_raw_strings", "__cpp_ref_qualifiers",
    "__cpp_return_type_deduction", "__cpp_rtti", "__cpp_rvalue_references",
    "__cpp_sized_deallocation", "__cpp_static_assert", "__cpp_structured_bindings",
    "__cpp_template_template_args", "__cpp_threadsafe_static_init", "__cpp_unicode_literals",
    "__cpp_user_defined_literals", "__cpp_variable_templates", "__cpp_variadic_templates",
    "__cpp_variadic_using", "defined", "true", "false",
})
_BOTH_DEFINE_RE = re.compile(r"__CUDA_ARCH_FEAT_SM\w+\Z")
# Every predefined macro whose meaning differs between the two: those only nvcc's device pass
# defines (about 2,400, from the glibc and CUDA headers it force-includes), those both spell
# differently (NULL), and NVRTC's own (NV_IS_DEVICE, va_start), measured by
# scripts/gen_macro_gap.py. A reserved name (two underscores, or one and a capital) in a
# conditional counts as one of these too, so a host whose glibc adds such names stays covered.
_MACRO_GAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "macro_gap.json")


@functools.lru_cache(maxsize=1)
def _gap_data() -> Tuple[frozenset, frozenset]:
    with open(_MACRO_GAP_PATH) as fh:
        data = json.load(fh)
    return frozenset(data["names"]), frozenset(data["header_functions"])


def _macro_gap_names() -> frozenset:
    return _gap_data()[0]


@functools.lru_cache(maxsize=512)
def _call(name: str):
    """A call of ``name``: the name, optional template arguments, then "(", and not a member
    (``p->max(``, ``v.min(``)."""
    return re.compile(r"(?<![A-Za-z0-9_.])(?<!->)" + re.escape(name)
                      + r"\s*(?:<[^;(){}]*>\s*)?\(")


def _header_functions() -> frozenset:
    """The device functions CUDA's headers define (``__shfl_down_sync``, ``atomicAdd``). nvcc's
    line table names their inlined code at the header line, called from the user's line, which
    ktime shows as "inlined from <header>"; NVRTC's names the user's line alone."""
    return _gap_data()[1]


_RESERVED = re.compile(r"_[A-Z_]")
_CONDITIONAL = re.compile(r"^[ \t\f\v]*#[ \t\f\v]*(?:if|ifdef|ifndef|elif|elifdef|elifndef)\b([^\n]*)",
                          re.M)
_DEFINE_FULL = re.compile(r"^[ \t\f\v]*#[ \t\f\v]*define[ \t\f\v]+([A-Za-z_]\w*)(?:\(([^)]*)\))?([^\n]*)",
                          re.M)
_UNDEF = re.compile(r"^[ \t\f\v]*#[ \t\f\v]*undef[ \t\f\v]+([A-Za-z_]\w*)", re.M)
_IDENT = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z_]\w*")


def _macro_gap(code: str, opts: List[str]) -> Optional[str]:
    """The first macro a conditional tests, directly or through the file's own macros, that nvcc
    and NVRTC may define differently, with the conditional's line, or None. A name neither
    predefines and the file does not define reads 0 under both, so it does not count."""
    logical = code.replace("\\\n", "\x01")          # a spliced line is one logical line
    bodies: Dict[str, list] = {}
    for m in _DEFINE_FULL.finditer(logical):
        params = set(_IDENT.findall(m.group(2) or "")) | {"__VA_ARGS__", "__VA_OPT__"}
        bodies.setdefault(m.group(1), []).append((params, m.group(3)))
    own = set(bodies) | set(_UNDEF.findall(logical))
    for o in opts:
        if o.startswith(("-D", "-U")):
            name, _, value = o[2:].partition("=")
            own.add(name)
            if o.startswith("-D"):
                bodies.setdefault(name, []).append((set(), value))
    seen: set = set()
    gap = _macro_gap_names()
    std = any(o.startswith(("-std=", "--std=")) for o in opts)   # __cpp_* follow the standard

    def differs(name: str) -> Optional[str]:
        # a name only nvcc predefines differs even when the file defines it, since its own
        # definition may sit under #ifndef; any other name not defined here is 0 under both.
        # A walk with its own stack (a long alias chain must not exhaust Python's).
        stack = [name]
        while stack:
            n = stack.pop()
            if n in gap or (std and n[:6] == "__cpp_"):
                return n
            if n in _BOTH_DEFINE or _BOTH_DEFINE_RE.match(n):
                continue
            if _RESERVED.match(n):
                return n
            if n not in own or n in seen:
                continue
            seen.add(n)
            for params, body in bodies.get(n, ()):
                if "##" in body:                    # a pasted name is known only after expansion
                    return n
                stack.extend(ident for ident in _IDENT.findall(body) if ident not in params)
        return None

    for m in _CONDITIONAL.finditer(logical):
        for name in _IDENT.findall(m.group(1)):
            bad = differs(name)
            if bad:
                line = logical.count("\n", 0, m.start()) + logical.count("\x01", 0, m.start()) + 1
                return f"{bad}, line {line}"
    return None


# an anonymous namespace mangles its kernels' names with a hash of the file under nvcc and with
# zeros under NVRTC, so the two builds would name the same kernel differently
_ANON_NAMESPACE = re.compile(r"(?<![A-Za-z0-9_])namespace\s*\{")
# a macro that spells namespace may open an anonymous one where it expands
_NAMESPACE_MACRO = re.compile(r"^[ \t\f\v]*#[ \t\f\v]*define\b[^\n]*(?<![A-Za-z0-9_])namespace(?![A-Za-z0-9_])",
                              re.M)

# GNU's typeof, which nvcc takes and NVRTC does not (inline SASS's marked copy uses it)
_TYPEOF = re.compile(r"(?<![A-Za-z0-9_])(?:__typeof__|__typeof|typeof)(?![A-Za-z0-9_])")
# the names inline SASS's rewrite gives its binders and helpers (inline_sass/rewrite.py)
_INLINE_SASS_REWRITE = re.compile(r"(?<![A-Za-z0-9_])__is[0-9]+_[A-Za-z]")

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PROBE_WORDS = frozenset({"__has_include", "__has_include_next", "__has_embed"})
_TYPEOF_WORDS = frozenset({"__typeof__", "__typeof", "typeof"})
# a pasted token, ## or its digraph %:%: (include_guard maps %: to "# ")
_PASTE = re.compile(r"#[ \t]*#")

# host-only constructs, read in code with comments and literals blanked
_HOST = (
    (re.compile(r"(?<![A-Za-z0-9_])main\s*\("), "main()"),
    (re.compile(r"<<<"), "a <<<...>>> kernel launch"),
    (re.compile(r"(?<![A-Za-z0-9_.>:])cuda[A-Z][A-Za-z0-9_]*\s*\("), "a CUDA runtime call"),
)

# nvcc flags NVRTC spells the same, exactly or as a prefix
_SAME_EXACT = frozenset({"--use_fast_math", "-use_fast_math", "--restrict", "-restrict",
                         "--extra-device-vectorization", "-extra-device-vectorization"})
_SAME_PREFIX = ("--ftz=", "-ftz=", "--prec-div=", "-prec-div=", "--prec-sqrt=", "-prec-sqrt=",
                "--fmad=", "-fmad=", "-std=", "--std=")
_MAXREG = re.compile(r"--?maxrregcount=([0-9]+)")
_OPT = re.compile(r"-O[0-3]")
_PTXAS = re.compile(r"(?:-Xptxas|--ptxas-options)=(.*)")
_LINEINFO = frozenset({"-lineinfo", "--generate-line-info"})
#: the ptxas options passed on: code-generation switches, none naming a file
_SAFE_PTXAS = re.compile(r"-O[0-3]|-v|--verbose|--?maxrregcount=[0-9]+|--?allow-expensive-optimizations"
                         r"(?:=(?:true|false))?|-dlcm=c[ag]|-dscm=(?:cg|wt)|--?warn-on-[a-z-]+")
_DEFINE_LONG = ("--define-macro=", "--undefine-macro=")


def _split_list(value: str) -> List[str]:
    return [v for v in value.split(",") if v]


def translate(extra: Optional[List[str]], *, lineinfo: bool, opt: str
              ) -> Tuple[Optional[List[str]], Optional[str]]:
    """nvcc's flags as NVRTC options (without the arch), or ``(None, why)`` for one NVRTC does
    not take. Include-path flags are dropped: an eligible source includes nothing, so they
    cannot change the compile. ``opt`` is nvcc's host optimisation level, which device code
    never sees."""
    if opt and not _OPT.fullmatch(opt):
        return None, f"NVRTC does not take the flag {opt}"
    out: List[str] = ["--generate-line-info"] if lineinfo else []
    flags = list(extra or [])
    i = 0
    while i < len(flags):
        f = flags[i]
        nxt = flags[i + 1] if i + 1 < len(flags) else None
        if not isinstance(f, str):
            return None, f"a flag is not text ({f!r})"
        if f in _SAME_EXACT or f.startswith(_SAME_PREFIX):
            out.append(f)
        elif _OPT.fullmatch(f):
            pass
        elif f in _LINEINFO:
            if "--generate-line-info" not in out:
                out.insert(0, "--generate-line-info")
        elif _MAXREG.fullmatch(f):
            out.append("--maxrregcount=" + _MAXREG.fullmatch(f).group(1))
        elif (f in ("-Xptxas", "--ptxas-options") and nxt is not None) or _PTXAS.fullmatch(f):
            values = _split_list(nxt if _PTXAS.fullmatch(f) is None else _PTXAS.fullmatch(f).group(1))
            bad = next((v for v in values if not _SAFE_PTXAS.fullmatch(v)), None)
            if bad is not None:
                return None, f"NVRTC does not take the ptxas option {bad}"
            out += ["--ptxas-options=" + v for v in values]
            i += _PTXAS.fullmatch(f) is None
        elif f in ("-D", "-U") and nxt is not None:
            out += [f + v for v in _split_list(nxt)]
            i += 1
        elif f.startswith(("-D", "-U")) and len(f) > 2:
            out += [f[:2] + v for v in _split_list(f[2:])]
        elif f.startswith(_DEFINE_LONG):
            key, _, value = f.partition("=")
            out += [("-D" if key == "--define-macro" else "-U") + v for v in _split_list(value)]
        elif f in ("-I", "--include-path", "-isystem") and nxt is not None:
            i += 1
        elif f.startswith(("-I", "--include-path=", "-isystem")):
            pass
        elif f == "-Xcompiler" and nxt == "-iquote" and i + 3 < len(flags) \
                and flags[i + 2] == "-Xcompiler":
            i += 3                                  # inline SASS's own quote dir
        else:
            return None, f"NVRTC does not take the flag {f}"
        i += 1
    return out, None


def plan(src_path: str, *, lineinfo: bool = True, opt: str = "-O3",
         extra: Optional[List[str]] = None, auto: bool = True) -> Tuple[Optional[Plan], Optional[str]]:
    """``(Plan, None)`` for a source NVRTC may build, else ``(None, why)``, where ``why`` finishes
    the sentence "NVRTC cannot build this source because ...". Every choice refuses what NVRTC
    cannot build here (an include, host code, a flag it lacks); ``auto`` also refuses what it
    would build differently from nvcc, so ``auto`` never changes a build's result."""
    for var in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        if (os.environ.get(var) or "").strip():
            return None, f"this server sets {var}, which only nvcc reads"
    opts, why = translate(extra, lineinfo=lineinfo, opt=opt)
    if why:
        return None, why
    try:
        with open(src_path, "rb") as fh:
            src = fh.read()
    except OSError as exc:
        return None, f"the source could not be read ({exc.strerror})"
    # a build checks one text more than once (its PTX, a retry): answer those from memory
    key = (hashlib.sha1(src).digest(), tuple(opts), auto)
    with _plans_lock:
        why = _plans.get(key, 0)
    if why == 0:
        why = _source_why(src, opts, auto)
        with _plans_lock:
            _plans[key] = why
            while len(_plans) > 64:
                _plans.pop(next(iter(_plans)))
    return (None, why) if why else (Plan(src=src, filename=src_path, opts=opts), None)


_plans: Dict[tuple, Optional[str]] = {}
_plans_lock = threading.Lock()


def _source_why(src: bytes, opts: List[str], auto: bool, header_ok=None) -> Optional[str]:
    """Why NVRTC may not build ``src`` under ``opts``, or None. ``header_ok(line text)``, when
    given, accepts an include it says True of (the preview's toolkit headers)."""
    from . import include_guard
    found, code = include_guard.scan(src.decode("utf-8", "replace"))
    for line, kw, shown in found:
        if kw == "NUL":
            return f"line {line} holds a NUL byte"
        if header_ok is None or not header_ok(shown):
            return f"it includes a file ({shown or kw}, line {line})"

    def line(m) -> int:
        return code.count("\n", 0, m.start()) + 1

    # one pass collects the words; each exact pattern runs only when its word is there, so a
    # source that trips nothing costs one scan (each pattern alone is a pass of its own)
    words = set(_WORD.findall(code))
    if words & _PROBE_WORDS:
        m = _FILE_PROBE.search(code)
        if m:
            return f"it probes for a file ({m.group(0)}, line {line(m)})"
    host = (("main" in words, 0), ("<<<" in code, 1),
            (any(w[:4] == "cuda" and w[4:5].isupper() for w in words), 2))
    for present, k in host:
        m = _HOST[k][0].search(code) if present else None
        if m:
            return f"it has host code ({_HOST[k][1]}, line {line(m)})"
    # a typeof the file defines as its own macro is that macro, not GNU's
    typeofs = words & _TYPEOF_WORDS
    if typeofs:
        typeofs -= {d.group(1) for d in _DEFINE_FULL.finditer(code)}
    m = None
    for m in (_TYPEOF.finditer(code) if typeofs else ()):
        if m.group(0) in typeofs:
            break
    else:
        m = None
    if m:
        if _INLINE_SASS_REWRITE.search(code):
            return ("its inline SASS blocks compile through a rewrite that uses __typeof__, "
                    "which NVRTC lacks")
        return f"it uses {m.group(0)}, which NVRTC lacks (line {line(m)})"
    if not auto:
        return None
    # what NVRTC builds, but not as nvcc would: auto leaves these to nvcc
    m = (_ANON_NAMESPACE.search(code) or _NAMESPACE_MACRO.search(code)) if "namespace" in words else None
    if m:
        return ("it has an anonymous namespace, whose kernel names the two compilers mangle "
                f"differently (line {line(m)})")
    # a name whose meaning differs between the two reads differently wherever the code (or a -D
    # value) says it: M_PI declared as a constant, NULL's size, NV_IS_DEVICE in #ifdef
    defines = " ".join(o[2:].partition("=")[2] for o in opts if o.startswith("-D"))
    d_words = set(_WORD.findall(defines))
    words |= d_words
    named = words & _macro_gap_names()
    if any(o.startswith(("-std=", "--std=")) for o in opts):
        named |= {w for w in words if w[:6] == "__cpp_"}       # they follow the chosen standard
    if named:
        first = min(named)
        m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(first) + r"(?![A-Za-z0-9_])", code)
        where = f", line {line(m)}" if m else ""
        return f"it names a macro the two compilers define differently ({first}{where})"
    # a call (``y0(x)``, ``std::sqrt(x)``), not a variable, member or type of that name; a name in
    # a macro body or a -D value may be called through the macro, so it counts wherever it is
    named = words & _header_functions()
    if named:
        logical = code.replace("\\\n", "\x01")
        in_macros = set(_WORD.findall(" ".join(m.group(3) for m in _DEFINE_FULL.finditer(logical))))
        called = {n for n in named if n in d_words or n in in_macros or _call(n).search(code)}
    else:
        called = set()
    if called:
        first = min(called)
        m = _call(first).search(code) or re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(first) + r"(?![A-Za-z0-9_])", code)
        where = f", line {line(m)}" if m else ""
        return (f"it calls a function a header defines ({first}{where}), whose inlined code "
                "only nvcc's line table names at that header")
    m = _PASTE.search(code)
    if m:
        return f"it pastes tokens (line {line(m)}), whose results no check sees"
    if "##" in defines or "%:%:" in defines:
        return "a -D value pastes tokens, whose results no check sees"
    if "namespace" in defines:
        return "a -D value says namespace, which may open an anonymous namespace"
    gap = _macro_gap(code, opts)
    if gap:
        return f"it tests a macro that nvcc and NVRTC may define differently ({gap})"
    return None


# --- the warm compiler --------------------------------------------------------------------------

_in_process: Optional[Callable[[bytes, str, List[str]], dict]] = None
_in_process_id: Optional[dict] = None   # what made_by and the memo key name it by
_registrations = [0]
#: the longest one NVRTC compile may take, within any shorter operation deadline
COMPILE_TIMEOUT_S = 900.0


def set_in_process_compiler(fn: Optional[Callable[[bytes, str, List[str]], dict]]) -> None:
    """Compile in this process with ``fn(src, filename, opts) -> reply`` instead of the warm server
    (``kerneltools.nvrtc_compile.compile_here`` is one); None removes it. No product path installs one:
    the tests use it to stand in for NVRTC without starting the warm server.

    The memo key and each compile's note name it by the NVRTC library this process calls
    (``kerneltools.cuda_toolchain.nvrtc_identity``). ``compile_here`` is a function of that
    library alone; any other function is named by its registration in this process too, since
    nothing says what it does (two closures of one function can pass other options), so its
    builds are never served to another registration or another process."""
    global _in_process, _in_process_id
    _in_process, _in_process_id = fn, None
    if fn is None:
        return
    from kerneltools.cuda_toolchain import nvrtc_identity
    from kerneltools.nvrtc_compile import compile_here
    lib = nvrtc_identity()
    if lib is None:
        return                           # unnamed: a build it compiles keeps no memo entry
    _registrations[0] += 1
    _in_process_id = {"nvrtc": lib} if fn is compile_here else {
        "nvrtc": lib, "compiler": f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}",
        "registration": [os.getpid(), _process_start(), _registrations[0]]}


def _process_start() -> Optional[int]:
    """When this process started (rsi_core.identity), so a registration is never another's."""
    from rsi_core import identity
    return identity.process_start_ns()


def unavailable_reason() -> Optional[str]:
    """Why this process may not compile with NVRTC, or None (the server may still fail to start)."""
    if (os.environ.get(ENV_VAR) or "").strip().lower() in ("0", "off", "no", "false"):
        return f"NVRTC is turned off on this server ({ENV_VAR}=off)"
    return None


def prewarm(arch: str) -> Optional[str]:
    """Start the warm compiler now (the serve's start calls it), so the first build meets it warm;
    why it did not start, or None."""
    why = unavailable_reason()
    if why or _in_process is not None:
        return why
    from kerneltools.nvrtc_compile import identity, server
    if identity((arch,)) is not None:
        return None
    # A failed start is remembered for a while, so this asks again without a second start.
    return server((arch,))[1] or "the NVRTC compiler did not start"


def _release_nvrtc() -> Optional[dict]:
    """The NVRTC of the release this process compiles with now, when that is not toolkit.RELEASE:
    ``{"lib", "builtins", "version", "identity"}`` of its install (kerneltools.cuda_toolchain
    .install_nvrtc, by content through rsi_core.identity.tool), or None for toolkit.RELEASE, whose
    NVRTC is the warm server's. A release whose install has no NVRTC raises toolkit.FrontendRefused."""
    from rsi_core import identity, toolkit
    root = toolkit.frontend_root(active_release())
    if root is None:
        return None
    from kerneltools.cuda_toolchain import install_nvrtc
    nv = install_nvrtc(root)
    if nv is None:
        raise toolkit.FrontendRefused(f"CUDA {active_release()} on this server has no NVRTC library")
    try:
        nv["identity"] = identity.tool(nv["lib"], [nv["builtins"]])
    except OSError:
        nv["identity"] = None
    return nv


class _Stop:
    """A cancel callable and a deadline as the event include_jail's child watches (``is_set``)."""

    def __init__(self, cancel, timeout: Optional[float]):
        import time
        self.cancel, self.until = cancel, None if timeout is None else time.monotonic() + timeout
        self.timed_out = False

    def is_set(self) -> bool:
        import time
        if self.until is not None and time.monotonic() > self.until:
            self.timed_out = True
        return self.timed_out or bool(self.cancel and self.cancel())


def _compile_release(nv: dict, p: Plan, opts: List[str], cancel, timeout: Optional[float]
                     ) -> Tuple[Optional[dict], Optional[str]]:
    """One compile with another release's NVRTC, in a jailed child of its own
    (kerneltools.include_jail.compile_jailed, which reads no file): the warm server holds the pinned
    release's NVRTC alone, and a library once loaded stays. Its reply names the files that compiled
    it (``made_by``), by the same identity the memo key took (:func:`memo_identity`)."""
    from kerneltools import include_jail
    from kerneltools.cuda_toolchain import identity_of_files, install_nvrtc_env
    stop = _Stop(cancel, timeout)
    token = include_jail.STOP.set(stop)
    try:
        # with the warm server's per-compile limits, so another release never compiles with looser ones
        reply = include_jail.compile_jailed(p.src, p.filename, opts, env=install_nvrtc_env(nv), limited=True)
    except include_jail.CompileStopped:
        return None, "timed out" if stop.timed_out else "cancelled"
    except (include_jail.JailUnavailable, RuntimeError, OSError, ValueError) as exc:
        return None, f"NVRTC {nv['version']} did not run ({type(exc).__name__})"   # its words may name paths
    finally:
        include_jail.STOP.reset(token)
    files = reply.pop("nvrtc", None)
    reply["made_by"] = identity_of_files(files) if files else None
    return reply, None


def memo_identity(choice: str, arch: str):
    """What a build memo keys on for ``choice``: ``"nvcc"``, or the choice with the warm
    compiler's identity (None when NVRTC is not available here, so such a build used nvcc). On
    another release than toolkit.RELEASE it names that release's NVRTC by content."""
    if choice == "nvcc":
        return "nvcc"
    nv = _release_nvrtc() if unavailable_reason() is None and _in_process is None else None
    if nv is not None:
        return {"choice": choice, "nvrtc": nv["identity"], "in_process": None}
    ident = None
    if unavailable_reason() is None and _in_process is None:
        from kerneltools.nvrtc_compile import identity
        ident = identity((arch,))
    return {"choice": choice, "nvrtc": ident,
            "in_process": None if _in_process is None else _in_process_id}


def compile_source(p: Plan, arch: str, *, cancel=None, timeout: Optional[float] = None
                   ) -> Tuple[Optional[dict], Optional[str]]:
    """``(reply, None)`` from NVRTC (``rc``, ``log``, ``code`` as bytes, ``is_cubin``, ``ptx``), or
    ``(None, why)`` when NVRTC did not run (``"cancelled"`` when ``cancel()`` turned true first,
    ``"timed out"`` past ``timeout`` seconds)."""
    opts = _options(arch, p.opts)
    why = unavailable_reason()
    if why:
        reply = None
    elif _in_process is not None:
        reply = _in_process(p.src, p.filename, opts)
    elif (nv := _release_nvrtc()) is not None:
        reply, why = _compile_release(nv, p, opts, cancel, timeout)
    else:
        from kerneltools.nvrtc_compile import compile_warm
        reply, why = compile_warm(p.src, p.filename, opts, cancel=cancel, timeout=timeout)
    # the next note on this thread (nvtools notes each compile right after it) says whether NVRTC
    # ran and which NVRTC made the bytes: the in-process compiler as it is named, or the warm
    # server the reply names (see memo_mismatch)
    made = None if reply is None else ({"in_process": _in_process_id} if _in_process is not None
                                       else reply.get("made_by"))
    _tls.last = (reply is not None, made)
    return reply, why


# --- what each compile used ---------------------------------------------------------------------

_used: Dict[str, Tuple[str, Optional[str]]] = {}   # realpath -> (compiler, why not NVRTC)
# a build's kernel directory (realpath for a source outside the serve's work dir) -> what every
# compile under it noted since the build began (begin_build), whatever file it compiled (the
# main, its shadow split copy): the compilers, the NVRTC that made each NVRTC cubin, and whether
# NVRTC was asked and did not run
_notes: Dict[str, dict] = {}
_used_lock = threading.Lock()


def _notes_key(path: str) -> str:
    kdir = _kernel_dir(path)
    return os.path.realpath(kdir if kdir is not None else path)


def _begin_notes(src_path: str) -> None:
    _tls.last = None                     # nothing a compile before this build left unnoted
    with _used_lock:
        _notes[_notes_key(src_path)] = {"compilers": set(), "made_by": [], "unran": False}
        while len(_notes) > 256:
            _notes.pop(next(iter(_notes)))


def note(src_path: str, compiler: str, why: Optional[str] = None) -> None:
    """Record that ``src_path`` last compiled with ``compiler`` (and why not NVRTC, if not)."""
    real = os.path.realpath(src_path)
    last, _tls.last = getattr(_tls, "last", None), None
    with _used_lock:
        _used[real] = (compiler, why)
        while len(_used) > 256:
            _used.pop(next(iter(_used)))
        rec = _notes.setdefault(_notes_key(src_path),
                                {"compilers": set(), "made_by": [], "unran": False})
        rec["compilers"].add(compiler)
        if compiler == "nvrtc":
            rec["made_by"].append(None if last is None else last[1])
        elif last is not None and not last[0]:
            rec["unran"] = True
        while len(_notes) > 256:
            _notes.pop(next(iter(_notes)))


def used(src_path: str) -> Tuple[Optional[str], Optional[str]]:
    """``(compiler, why not NVRTC)`` of ``src_path``'s last compile in this process."""
    with _used_lock:
        return _used.get(os.path.realpath(src_path), (None, None))


def memo_mismatch(keyed, src_path: str) -> Optional[str]:
    """Why a build memo must not record this build under a key whose compiler part is ``keyed``
    (:func:`memo_identity`, taken before the compile), or None when the key names what made every
    compile of the build. The key names nvcc, the in-process compiler, or the warm server that
    answered then, and each warm reply names the server that compiled it (``made_by``). A compile
    by NVRTC under a key taken while no NVRTC answered (a server that started a moment later), by
    another server than the key names (one replaced in between), a fallback to nvcc because NVRTC
    did not run under a key that names it (a server that stopped), and a build this process kept
    no note of would each leave bytes under a key that does not say what made them."""
    with _used_lock:
        rec = _notes.get(_notes_key(src_path))
        rec = None if rec is None else dict(rec, made_by=list(rec["made_by"]))
    if not rec or not rec["compilers"]:
        return "the memo is off for this build: no note says which compiler built it"
    keyed = keyed if isinstance(keyed, dict) else {}
    for made in rec["made_by"]:
        if made is not None and (made == keyed.get("nvrtc") or (
                keyed.get("in_process") is not None and made == {"in_process": keyed["in_process"]})):
            continue
        if keyed.get("nvrtc") is None and not keyed.get("in_process"):
            return ("the memo is off for this build: it compiled with NVRTC, but its key was "
                    "taken while no NVRTC answered")
        return ("the memo is off for this build: an NVRTC other than the one its key names "
                "compiled it")
    if rec["unran"] and (keyed.get("nvrtc") is not None or keyed.get("in_process")):
        return ("the memo is off for this build: NVRTC did not run for it, so nvcc built it, but "
                "its key names NVRTC")
    return None


def build_record(src_path: str) -> dict:
    """A build reply's ``compiler``: the kernel's choice, the compiler its last compile here used,
    and, when that was nvcc under ``auto``, why not NVRTC."""
    choice = choice_for(src_path)
    compiler, why = used(src_path)
    out = {"choice": choice, "used": compiler or ("nvcc" if choice == "nvcc" else None)}
    if why and choice != "nvcc":
        out["why"] = why
    release = active_release()
    if release != _pinned_release():
        # another release than the pin made it: which, and its exact build, for the page's line
        # "Built with NVCC 13.0, tools 13.5" and its hover; a pinned build's record stays as it was
        from rsi_core import toolkit
        out["cuda"] = release
        if out["used"] == "nvrtc":
            nv = _release_nvrtc()
            out["build"] = nv and nv["version"]
        else:
            out["build"] = toolkit.frontend_build(release)
        out["tools"] = toolkit.VERSION
    return out


# --- the preview: NVRTC's listing ahead of nvcc's -----------------------------------------------
#
# A kernel whose source includes toolkit headers (cuda_bf16.h, cooperative_groups.h, cuda/std/...)
# compiles with nvcc under auto, and nvcc spends most of a compile parsing those headers. The
# preview compiles the build's split tree with the warm NVRTC beside nvcc's split compile, so the
# first rows reach the page sooner, marked as a preview (pipeline.build_artifact). nvcc still makes
# every byte the build keeps: the saved version, the cubin a run reads and both sides of the proof.
# When nvcc's split lands, its code bytes and rows are compared with the preview's; a preview that
# differs, or that NVRTC could not compile, is replaced by nvcc's rows and the kernel shows no
# preview again (PREVIEW_OFF_FILE in its directory) until the toolkit release changes.
#
# It is off unless the operator turns it on (PREVIEW_ENV): since the build path sends nvcc's own
# first view sooner, the preview no longer reached the screen first in the page's measurement, and it
# held one of the box's nvdisasm slots for its own listing, which nvcc's listing then waited for
# (docs/perf/EDIT_LOOP.md section 15). Off, a build starts no NVRTC compile, lists nothing and takes
# no slot for it.

#: the operator switch: "on" (or 1, yes, true) shows NVRTC's preview; unset, or anything else, shows
#: nvcc's rows alone
PREVIEW_ENV = "KSCOPE_NVRTC_PREVIEW"
PREVIEW_ON = ("1", "on", "yes", "true")
#: in a kernel's directory: why its preview is off, as JSON ``{"why", "cuda"}``
PREVIEW_OFF_FILE = ".nvrtc_preview_off"
_TOOLKIT_INCLUDE = re.compile(r"\s*#\s*include\s*<([^<>\s]+)>\s*(?://.*|/\*.*)?")


def preview_refusal(src_path: str) -> Optional[str]:
    """Why a build of ``src_path``'s kernel shows no NVRTC preview, or None: the operator did not
    turn it on, the kernel is no serve kernel, its compiler is not the default auto on the pinned
    release, or an earlier preview of it disagreed with nvcc or failed (:func:`remember_no_preview`).
    The switch is read first, so a serve that leaves it off asks nothing else."""
    if (os.environ.get(PREVIEW_ENV) or "").strip().lower() not in PREVIEW_ON:
        return f"the NVRTC preview is off on this server ({PREVIEW_ENV}=on turns it on)"
    why = unavailable_reason()
    if why:
        return why
    kdir = _kernel_dir(src_path)
    if kdir is None:
        return "the source is no kernel of this serve"
    choice, release = _kernel_choice(kdir)
    if choice != "auto" or release != _pinned_release():
        return "the kernel's compiler is not the default (auto) on the pinned CUDA release"
    return preview_off(kdir)


def preview_off(kdir: str) -> Optional[str]:
    """Why the kernel at ``kdir`` shows no preview, from its PREVIEW_OFF_FILE, or None."""
    try:
        with open(os.path.join(kdir, PREVIEW_OFF_FILE)) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("cuda") != _pinned_release():
        return None                     # another release may preview it rightly
    return str(rec.get("why") or "an earlier NVRTC preview of this kernel was wrong")


def remember_no_preview(src_path: str, why: str) -> None:
    """``src_path``'s kernel shows no preview from now on, because ``why``."""
    kdir = _kernel_dir(src_path)
    if kdir is None:
        return
    from rsi_core import io as _rio
    with contextlib.suppress(OSError):
        _rio.atomic_write_bytes(os.path.join(kdir, PREVIEW_OFF_FILE),
                                json.dumps({"why": why, "cuda": _pinned_release()}).encode(),
                                fsync=False)


@functools.lru_cache(maxsize=4)
def toolkit_include_dirs(nvcc: str) -> Tuple[str, ...]:
    """The include directories of the toolkit whose ``nvcc`` builds: ``<top>/include`` and its
    ``cccl`` (cuda/std, cub and thrust), else ``<top>/targets/<target>/include`` when only that holds
    the headers. ``<top>/include`` is a deb toolkit's link to the targets folder, a wheel-built
    toolkit's own folder (Modal's), and the folder the NVRTC child's chroot copies on a kernel
    without Landlock (kernelbox/modal_shared.py), which takes no ``..`` in a path. The spelling
    differs from nvcc.profile's ``<bin>/..``, but only the toolkit-header frames the check leaves
    out name these directories (nvrtc_preview.difference)."""
    import glob
    top = os.path.normpath(os.path.join(os.path.dirname(nvcc), os.pardir))
    inc = os.path.join(top, "include")
    if not os.path.isfile(os.path.join(inc, "cuda_runtime.h")):
        found = sorted(glob.glob(os.path.join(top, "targets", "*-linux", "include")))
        inc = found[0] if len(found) == 1 else inc
    return tuple(d for d in (inc, os.path.join(inc, "cccl")) if os.path.isdir(d))


def preview_plan(src_path: str, filename: str, *, opt: str, extra: Optional[List[str]]
                 ) -> Tuple[Optional[Plan], Optional[str]]:
    """``(Plan, None)`` for a preview of ``src_path`` (a split tree's main file), named
    ``filename`` in its line table as nvcc names it, else ``(None, why)``. The source may include
    toolkit headers by ``<...>`` alone, each found under :func:`toolkit_include_dirs` and not beside
    the source, where nvcc would find another file first."""
    from .nvtools_compile import tool_path
    dirs = toolkit_include_dirs(tool_path("nvcc"))
    if not dirs:
        return None, "the toolkit's include directory was not found"
    opts, why = translate(extra, lineinfo=True, opt=opt)
    if why:
        return None, why
    try:
        with open(src_path, "rb") as fh:
            src = fh.read()
    except OSError as exc:
        return None, f"the source could not be read ({exc.strerror})"
    here = os.path.dirname(src_path)

    def toolkit_header(shown: str) -> bool:
        m = _TOOLKIT_INCLUDE.fullmatch(shown or "")
        name = m and m.group(1)
        return bool(name) and ".." not in name.split("/") and not os.path.isabs(name) \
            and not os.path.lexists(os.path.join(here, name)) \
            and any(os.path.isfile(os.path.join(d, name)) for d in dirs)
    why = _source_why(src, opts, False, header_ok=toolkit_header)
    if why:
        return None, why
    return Plan(src=src, filename=filename, opts=opts + [f"--include-path={d}" for d in dirs]), None


def compile_preview(p: Plan, arch: str, *, cancel=None) -> Tuple[Optional[dict], Optional[str]]:
    """:func:`compile_source` for a preview plan: the warm server's child may read the toolkit's
    include directories the plan names, and nothing else."""
    opts = _options(arch, p.opts)
    if _in_process is not None:
        return _in_process(p.src, p.filename, opts), None
    from kerneltools.nvrtc_compile import compile_warm
    return compile_warm(p.src, p.filename, opts, cancel=cancel, timeout=COMPILE_TIMEOUT_S,
                        trusted_includes=True)


def refusal_text(why: str) -> str:
    """The one sentence a ``nvrtc`` build refuses with."""
    return f"NVRTC cannot build this source because {why}, so choose CUDA or NVCC as its compiler."


def _options(arch: str, opts: List[str]) -> List[str]:
    """NVRTC's options for a build: the arch, the plan's, and no quoted line under a message, as
    for nvcc (nvtools.NO_QUOTED_LINE)."""
    from .nvtools import NO_QUOTED_LINE         # local: nvtools imports this module
    return [f"--gpu-architecture={arch}", *opts, NO_QUOTED_LINE]


def argv_label(src_path: str, arch: str, opts: List[str]) -> List[str]:
    """The argv a CompletedProcess of an NVRTC compile reports (no process ran)."""
    return ["nvrtc", *_options(arch, opts), shlex.quote(src_path)]

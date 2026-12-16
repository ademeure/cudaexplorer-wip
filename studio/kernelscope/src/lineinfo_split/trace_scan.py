"""The value trace's compile seam: nvcc run with ``--keep --verbose`` so the marker scan
reads exactly the text cicc compiled, every command nvcc ran checked against the toolkit's
own (cicc, ptxas, no device link, no injected toolchain), header-search values that nvcc's
shell quoting keeps inert, and the redacted preprocessed-source view built on the same
machinery."""
from __future__ import annotations

import bisect
import os
import re
import shutil
import subprocess
import tempfile
from typing import Callable, List, NamedTuple, Optional, Tuple

from . import libraries, nvrtc_path, nvtools
from .depscache import nvcc_options


def _unsupported(reason: str, **detail) -> dict:
    return {"error": "unsupported", "reason": reason, **detail}


class TraceRefused(Exception):
    """A value trace's refusal on its way out: ``payload`` is what the trace returns
    (mcp_trace._trace catches it once)."""

    def __init__(self, payload: dict):
        super().__init__(payload.get("reason"))
        self.payload = payload

    @classmethod
    def unsupported(cls, reason: str, **detail) -> "TraceRefused":
        return cls(_unsupported(reason, **detail))

    @classmethod
    def mcp(cls, e, reason: Optional[str] = None) -> "TraceRefused":
        """A boundary error (a KboxMcpError), in its own words unless ``reason`` says more."""
        return cls({"error": "mcp", "stage": e.stage, "reason": reason or str(e), "hint": e.hint})


# CUDA 13.4 nvcc normally resolves cicc through its toolkit profile.
_CICC_ARGV0 = '"$CICC_PATH/cicc"'
_CICC_LINE = re.compile(r'"?(?:[^"\s]*/)?cicc"?(?:\s|$)')

# Only CUDA 13.4 nvcc-generated cicc options are accepted.
# cicc preprocesses again: extra defines/control files can introduce unscanned markers.
_CICC_OWN_FLAGS = frozenset({
    "--c++03", "--c++11", "--c++14", "--c++17", "--c++20", "--c++23",
    "--static-host-stub", "--host-stub-linkage-explicit",
    "--device-hidden-visibility", "--display_error_number",
    "--allow_managed", "-m64", "--no-version-ident", "-tused",
    "--gen_module_id_file", "--simt-only", "--enable-tile", "--device-c",
    "--partial-link", "--keep-device-functions", "--relaxed_constexpr",
    "--extended-lambda", "--no_host_device_initializer_list",
    "--no_host_device_move_forward", "-fast-math", "--gen_div_approx_ftz",
    "--gen_div_approx_no_ftz",
    "-kernel-params-are-restrict", "-extra-device-vectorization",
    "-generate-line-info", "--debug_mode", "-g", "-O0", "-show-src",
    "-inline-info", "-w", "--brief_diagnostics", "--promote_warnings",
    "--lossy_conversion_warning", "--device-syntax-only", "-jobserver",
    "-v2"})
# Options with a separate value.
_CICC_OWN_VALUED = frozenset({
    "-arch", "--orig_src_file_name", "--orig_src_path_name",
    "--include_file_name", "--module_id_file_name", "--gen_c_file_name",
    "--stub_file_name", "--gen_device_file_name", "-o", "-maxreg",
    "--diag_suppress", "--diag_error", "--diag_warn", "--error_limit",
    "--frandom-seed", "-split-compile"})
# Options with name=value.
_CICC_OWN_ASSIGNED = frozenset({
    "--gnu_version", "-ftz", "-prec_div", "-prec_sqrt", "-fmad",
    "--context_limit", "--pending_instantiations", "-jump-table-density",
    "--unicode_source_kind"})

# ptxas must be the assembler on nvcc’s toolkit PATH.
_PTXAS_ARGV0 = "ptxas"
_PTXAS_LINE = re.compile(r'"?(?:[^"\s]*/)?ptxas"?(?:\s|$)')
# Allow CUDA 13.4 ptxas code-generation options, excluding alternate PTX/options inputs and exits.
# Values must be attached except the explicit spaced forms below: -O 3 reads file 3.
_PTXAS_OPTIONS = frozenset({
    "--Ofast-compile", "-Ofc", "--allow-expensive-optimizations",
    "-allow-expensive-optimizations", "--compile-as-tools-patch",
    "-astoolspatch", "--compile-only", "-c", "--compiler-annotations",
    "-annotate", "--def-load-cache", "-dlcm", "--def-store-cache", "-dscm",
    "--device-debug", "-g", "--device-function-maxrregcount",
    "-func-maxrregcount", "--device-stack-protector",
    "-device-stack-protector", "--disable-optimizer-constants",
    "-disable-optimizer-consts", "--disable-warnings", "-w",
    "--dont-merge-basicblocks", "-no-bb-merge", "--enable-func-clone-sc",
    "-enable-func-clone-sc", "--entry", "-e", "--extensible-whole-program",
    "-ewp", "--fmad", "-fmad", "--force-load-cache", "-flcm",
    "--force-store-cache", "-fscm", "--g-tensor-memory-access-check",
    "-g-tmem-access-check", "--generate-line-info", "-lineinfo",
    "--gno-tensor-memory-access-check", "-gno-tmem-access-check",
    "--gpu-name", "-arch", "--jobserver", "-jobserver",
    "--legacy-bar-warp-wide-behavior", "-legacy-bar-warp-wide-behavior",
    "--machine", "-m", "--make-errors-visible-at-exit",
    "-make-errors-visible-at-exit", "--maxntid", "-maxntid",
    "--maxrregcount", "-maxrregcount", "--minnctapersm", "-minnctapersm",
    "--opt-level", "-O", "--optimize-float-atomics", "-opt-fp-atomics",
    "--output-file", "-o", "--override-directive-values",
    "-override-directive-values", "--position-independent-code", "-pic",
    "--preserve-relocs", "-preserve-relocs", "--register-usage-level",
    "-regUsageLevel", "--return-at-end", "-ret-end", "--sanitize",
    "-sanitize", "--sp-bounds-check", "-sp-bounds-check", "--split-compile",
    "-split-compile", "--suppress-async-bulk-multicast-advisory-warning",
    "-suppress-async-bulk-multicast-advisory-warning",
    "--suppress-debug-info", "-suppress-debug-info",
    "--suppress-double-demote-warning", "-suppress-double-demote-warning",
    "--suppress-sparse-mma-advisory-info",
    "-suppress-sparse-mma-advisory-info", "--suppress-stack-size-warning",
    "-suppress-stack-size-warning", "--verbose", "-v", "--verbose2", "-v2",
    "--warn-on-double-precision-use", "-warn-double-usage",
    "--warn-on-local-memory-usage", "-warn-lmem-usage", "--warn-on-spills",
    "-warn-spills", "--warning-as-error", "-Werror"})
# Attached short values, e.g. -O3.
_PTXAS_RUN_ON = re.compile(r"-O[0-9]|-m(?:32|64)")
# Spaced values emitted by nvcc.
_PTXAS_VALUED = frozenset({"-o", "--output-file", "--fmad", "-fmad"})

# Inert shell characters; _run_words handles output redirection.
_SHELL_PLAIN = frozenset("-_=.,/+:@%>")


def _shell_words(line: str) -> Tuple[Optional[List[str]], Optional[str]]:
    """The words ``/bin/sh`` makes of one nvcc command line when it reads nothing
    specially -> ``(words, None)``, else ``(None, the character)``. nvcc runs each line
    through the shell (``k$HOME.cu`` was preprocessed into ``k/home/<user>.cpp1.ii``), so
    an expandable word, or a quote turning ``"2">x`` into a redirection, has no known
    value."""
    words, word, quoted = [], [], False
    parts = ""
    for ch in line:
        if quoted:
            if ch == '"':
                quoted = False
            elif ch in "$`\\>":
                return None, ch
            else:
                word.append(ch)
        elif ch == '"':
            if parts:
                return None, ch
            quoted, parts = True, "q"
        elif ch in " \t":
            if parts:
                words.append("".join(word))
                word, parts = [], ""
        elif ch.isalnum() or ch in _SHELL_PLAIN:
            if parts == "q":
                return None, '"'
            word.append(ch)
            parts = "b"
        else:
            return None, ch
    if quoted:
        return None, '"'
    if parts:
        words.append("".join(word))
    return words, None


def _scan_unavailable(why: str, fix: str = "Trace it without that flag.") -> dict:
    return _unsupported(
        f"The trace cannot read what its compile compiled: {why}, so it "
        "cannot show that the build is not an inline SASS marker twin; "
        f"nothing ran.{' ' + fix if fix else ''}",
        code="marker_scan_unavailable")


def _run_words(line: str, argv0: str, tool: str) -> Tuple[Optional[List[str]], Optional[dict]]:
    """One nvcc command line run as ``argv0`` -> ``(the words the shell gives ``tool``, its
    redirections removed, None)``, or ``(None, the refusal)``."""
    words, bad = _shell_words(line[len(argv0):])
    if words is None:
        return None, _scan_unavailable(
            f"the command line nvcc ran for its {tool} holds {bad!r}, which its shell reads "
            "specially", fix="Trace it without that character in its flags or file names.")
    argv, it = [], iter(words)
    for w in it:
        redirect = re.match(r"[12]?>", w)
        if redirect is not None and ">" not in w[redirect.end():]:
            if redirect.end() == len(w):
                next(it, None)
            continue
        argv.append(w)
    return argv, None


def _tool_argvs(runs: List[str], line_re, argv0: str, tool: str, other: str
                ) -> Tuple[List[List[str]], Optional[dict]]:
    """The words of every run of ``tool`` among ``nvcc --verbose``'s lines -> ``(argvs, None)``
    or ``([], the refusal)``: at least one run, each the toolkit's own (``argv0``; ``other``
    words one that is not)."""
    argvs = []
    for line in runs:
        if not line_re.match(line):
            continue
        if not line.startswith(argv0 + " "):
            return [], _scan_unavailable(f"nvcc ran {other}")
        argv, refusal = _run_words(line, argv0, tool)
        if refusal is not None:
            return [], refusal
        argvs.append(argv)
    if not argvs:
        return [], _scan_unavailable(f"nvcc showed no run of its {tool}", fix="")
    return argvs, None


def _cicc_inputs(runs: List[str], keep: str,
                 wrote: Optional[List[str]] = None
                 ) -> Tuple[List[str], Optional[dict]]:
    """``nvcc --verbose``'s lines -> ``(the files cicc compiled, None)`` or ``([], the
    refusal)``. Every cicc run must be the toolkit's own, with only nvcc's options, compiling
    one file nvcc preprocessed into ``keep`` (what the scan reads). Its ``-o`` goes into
    ``wrote`` for ``_ptxas_refusal``."""
    argvs, refusal = _tool_argvs(runs, _CICC_LINE, _CICC_ARGV0, "device compiler (cicc)",
                                 "a device compiler other than its toolkit's own cicc (a flag "
                                 "such as --dont-use-profile)")
    if refusal is not None:
        return [], refusal
    inputs, outputs = [], []
    for argv in argvs:
        named, i = [], 0
        while i < len(argv):
            w = argv[i]
            if w in _CICC_OWN_VALUED:
                i += 1
                if w == "-o" and i < len(argv):
                    outputs.append(os.path.abspath(argv[i]))
            elif not (w in _CICC_OWN_FLAGS
                      or ("=" in w
                          and w.split("=", 1)[0] in _CICC_OWN_ASSIGNED)):
                if w.startswith("-") or ">" in w:
                    return [], _scan_unavailable(
                        f"nvcc gave its device compiler (cicc) {w!r} besides the scanned "
                        "source (a flag such as -Xcicc, perhaps from an options file)")
                named.append(w)
            i += 1
        if len(named) != 1:
            return [], _scan_unavailable(f"its device compiler (cicc) compiled {len(named)} "
                                         "inputs, not the one scanned source")
        inputs.append(os.path.abspath(named[0]))
    home = os.path.realpath(keep)
    for path in inputs:
        if os.path.dirname(os.path.realpath(path)) != home:
            return [], _scan_unavailable(f"its device compiler (cicc) compiled {path}, not "
                                         "the preprocessed source nvcc kept for the trace")
    if wrote is not None:
        wrote.extend(outputs)
    return inputs, None


def _ptxas_refusal(runs: List[str], wrote: List[str]) -> Optional[dict]:
    """None when every ptxas run assembles one PTX cicc wrote, with its own options; else the
    refusal. So the cubin holds code only from the scanned text."""
    ours = {os.path.realpath(p) for p in wrote}
    argvs, refusal = _tool_argvs(runs, _PTXAS_LINE, _PTXAS_ARGV0, "assembler (ptxas)",
                                 "an assembler other than its toolkit's own ptxas")
    if refusal is not None:
        return refusal
    for argv in argvs:
        named, it = [], iter(argv)
        for w in it:
            if w in _PTXAS_VALUED:
                next(it, None)
            elif ">" in w or (w.startswith("-") and not (
                    w.split("=", 1)[0] in _PTXAS_OPTIONS
                    or _PTXAS_RUN_ON.fullmatch(w))):
                return _scan_unavailable(
                    f"nvcc gave its assembler (ptxas) {w!r}, an option ptxas does not list or "
                    "one that reads PTX or options from elsewhere (a flag such as -Xptxas, "
                    "perhaps from an options file)")
            elif not w.startswith("-"):
                named.append(w)
        for w in named:
            if os.path.realpath(os.path.abspath(w)) not in ours:
                return _scan_unavailable(
                    f"nvcc gave its assembler (ptxas) {w!r}, not the PTX its device compiler "
                    "wrote (a file through -Xptxas, or an option's value as a word of its own: "
                    "spell it --option=value)")
        if len(named) != 1:
            return _scan_unavailable(f"its assembler (ptxas) compiled {len(named)} inputs, "
                                     "not the one PTX its device compiler wrote")
    return None


# a device link or fatbinary may add code the scan never read; a one-cubin build runs neither
_LINK_LINE = re.compile(r'"?(?:[^"\s]*/)?(?:nvlink|fatbinary)"?(?:\s|$)')

# Environment-injected flags/compilers bypass request validation and can change compiled text.
_TOOLCHAIN_ENV = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN")
# Flags selecting a non-default host compiler.
_CCBIN_FLAGS = ("-ccbin", "--compiler-bindir")


def _link_refusal(runs: List[str]) -> Optional[dict]:
    """The refusal when ``nvcc --verbose`` ran its device linker or fatbin packer, or None."""
    for line in runs:
        m = _LINK_LINE.match(line)
        if m is not None:
            tool = "nvlink" if "nvlink" in line[:m.end()] else "fatbinary"
            return _scan_unavailable(
                f"nvcc ran its device linker ({tool}), which adds code from objects the scan "
                "never read (a flag such as -dlink or -Xnvlink, perhaps from an options file "
                "or NVCC_PREPEND_FLAGS)")
    return None


def _toolchain_refusal(extra: List[str]) -> Optional[dict]:
    """The refusal when the toolchain is not the plain default (the serve's env injects
    flags or a host compiler, or the flags name ``-ccbin``), or None: the host compiler
    writes the .ii the scan reads, and injected flags reach cicc unseen."""
    for var in _TOOLCHAIN_ENV:
        if (os.environ.get(var) or "").strip():
            return _scan_unavailable(
                f"the serve's environment sets {var}, which nvcc adds to every compile "
                "without a word in the request or its --verbose lines",
                fix=f"Unset {var} for the serve.")
    for w in extra:
        head = w.split("=", 1)[0]
        if head in _CCBIN_FLAGS:
            return _scan_unavailable(
                f"the trace's flags name a host compiler ({head}), and the scan reads the "
                "text it writes only after nvcc exits, so only nvcc's default one is trusted")
    return None


# header-search directories are scanned, so they may inject no files, options or programs
# (no -iquote in 13.4)
_TRACE_INCLUDE_SPACED = ("-I", "-isystem")
# nvcc comma-splits them and double-quotes them into shell commands
_TRACE_INCLUDE_DIR = re.compile(r"[A-Za-z0-9_./+%:][A-Za-z0-9_./+%:-]*")


def _header_search_values(flags) -> List[Tuple[str, Optional[str]]]:
    """``(option, value)`` for every header-search option (nvtools.HEADER_SEARCH) in spaced, ``=``
    and attached forms; None for a spaced option ending the list."""
    short = tuple(n for n in nvtools.HEADER_SEARCH if not n.startswith("--"))
    return [(name, v if isinstance(v, str) else None)
            for name, v, _form in nvcc_options(list(flags or ()), nvtools.HEADER_SEARCH, attached=short,
                                         lenient=True)
            if name is not None]


def _header_value_problem(v: Optional[str]) -> Optional[str]:
    """nvtools.header_value_problem, and an '@' anywhere in the value, which a trace's header-search values have
    always been refused for (the final gate before every nvcc start refuses only a leading one)."""
    if v and v.strip() and "@" in v:
        return "an '@'"
    return nvtools.header_value_problem(v)


def _header_search_refusal(flags, shown=None) -> Optional[dict]:
    """The refusal when a header-search value on any channel (caller flags, the trace's own
    directories, the probe runtime) is not one nvcc's double-quoting keeps whole and inert,
    or None: it could add host-compiler options no ``--verbose`` line shows. ``shown``
    redacts each value before it is quoted, because repr() escapes a newline the raw path
    holds, which no scrub of the quoted text would then match."""
    bad = []
    for name, v in _header_search_values(flags):
        why = _header_value_problem(v)
        if why is not None:
            bad.append(f"{name} with no value" if v is None
                       else f"{name} {(shown(v) if shown else v)!r} ({why})")
    if not bad:
        return None
    return _unsupported(
        "A trace hands every header-search directory to nvcc, which splits it at commas "
        f"and quotes each piece into a shell command. It was given {', '.join(bad)}, which "
        "no channel may carry (the request's flags, the source's directory or a CLI "
        "--include); nothing ran. Name the directory by a plain path: no comma, '@', "
        "leading '-', $, backquote, quote, backslash or newline (a blank is fine).",
        code="trace_flags_not_safe")


def _split_include_flags(flags: List[str]) -> Tuple[List[str], List[str]]:
    """``flags`` -> ``(flags without header-search flags and values, the header-search
    flags whose directory is not a plain path)``."""
    # narrower than nvcc_options on purpose: the carve-out takes only the spaced forms and an attached
    # plain -I path, so "-I=DIR" fails the attached -I pattern and "-isystem=DIR" stays with the
    # safe-flag check (validate_flags), and both are refused
    out: List[str] = []
    bad: List[str] = []
    it = iter(flags)
    for w in it:
        if not isinstance(w, str):
            out.append(w)
            continue
        if w in _TRACE_INCLUDE_SPACED:
            d = next(it, None)
            if not (isinstance(d, str) and _TRACE_INCLUDE_DIR.fullmatch(d)):
                bad.append(f"{w} with no directory" if d is None else f"{w} {d!r}")
            continue
        if len(w) > 2 and w.startswith("-I"):
            if not _TRACE_INCLUDE_DIR.fullmatch(w[2:]):
                bad.append(repr(w))
            continue
        out.append(w)
    return out, bad


def _trace_flags_refusal(nvcc_flags: Optional[List[str]]) -> Optional[dict]:
    """The refusal when the caller's nvcc flags are not all in the server's safe set (plus
    plain header-search paths), or None. A value trace compiles, runs and scans what it
    built, so whatever the serve's policy it refuses options files, ``-ccbin``, ``-Xcicc``,
    ``-Xnvlink`` and ``-dlink`` before the compile; the ``--verbose`` checks stay as defense
    in depth."""
    from .serve.nvcc_policy import validate_flags
    rest, bad_inc = _split_include_flags(nvcc_flags or [])
    _clean, err = validate_flags(rest, policy="safe")
    if err is None and not bad_inc:
        return None
    bad = [f for f in rest if isinstance(f, str) and validate_flags([f], policy="safe")[1]]
    named = bad_inc + [repr(f) for f in bad]
    if err is not None and not bad:
        named.append(err)
    return _unsupported(
        "A value trace compiles with only the server's safe nvcc flags and plain "
        "header-search directories, whatever the serve's policy, so its compile is the one "
        f"the scan reads. It was given {', '.join(named)}, which a value trace does not take "
        "(an options file, -ccbin, -Xcicc, -Xnvlink, -dlink, or a directory with a leading "
        "'-', a comma, a blank, a quote or a shell character); nothing ran. Trace it with "
        "the safe fast-math/codegen controls only.", code="trace_flags_not_safe")


def scan_refusal(*, extra: List[str], nvcc_flags: Optional[List[str]] = None,
                 lead: Optional[List[str]] = None) -> Optional[dict]:
    """The refusal a scanned compile gives its flags before anything runs, or None. The CUDA
    trace's build memo (trace_memo.py) runs nothing for a request this refuses."""
    flags = list(lead or []) + list(nvcc_flags or []) + list(extra)
    return (_trace_flags_refusal(nvcc_flags) or _header_search_refusal(flags)
            or _toolchain_refusal(flags))


def scanned_flags(keep: str, *, extra: List[str], nvcc_flags: Optional[List[str]] = None,
                  lead: Optional[List[str]] = None) -> List[str]:
    """The flags a scanned compile hands ``nvtools.compile_cubin``, its intermediates kept in
    ``keep``. The CUDA trace's build memo keys on the same flags."""
    return (list(lead or []) + list(nvcc_flags or []) + list(extra)
            + ["--keep", "--keep-dir", keep, "--verbose"])


def _compile_scanned(src: str, out: str, *, extra: List[str], shown=None,
                     nvcc_flags: Optional[List[str]] = None,
                     lead: Optional[List[str]] = None,
                     own_marker_offsets=None, traced: Optional[str] = None,
                     seen: Optional[dict] = None, **kw):
    """``nvtools.compile_cubin``, then the marker scan of the text cicc itself compiled ->
    ``(completed, refusal_or_None)``.

    ``nvcc_flags`` (caller/artifact flags, all in the safe set) lead the flags after only
    ``lead`` (the block trace's probe header and defines). ``own_marker_offsets``: ``src``
    is a block trace's SASS twin with marker loops its own rewrite wrote at these offsets;
    exactly those are allowed, each once, and any other loop refuses. ``traced``: the kernel a
    value trace instruments alone, which a marker refusal names. ``seen`` receives what the
    compile ran, for the build memo (trace_memo.py): ``keep``, the directory nvcc kept its
    intermediates in, ``runs``, nvcc's command lines, and ``texts``, each preprocessed text
    the scan read; a compile that fails leaves ``failed_texts`` instead, the preprocessed text it
    kept before it failed, if any.

    nvcc preprocesses a .cu into ``<name>.cpp1.ii`` and cicc compiles that; ``--keep`` into
    this compile's own directory and ``--verbose`` in the same run let the scan read exactly
    what became the cubin (every header, macro and ``#if`` resolved). No preprocessed text,
    no run; nor a text with directives cicc would act on again, a cicc or ptxas fed anything
    else, a device link, an injected toolchain, or a header-search value an '@' or '-' could
    turn into host-compiler options."""
    bad = scan_refusal(extra=extra, nvcc_flags=nvcc_flags, lead=lead)
    if bad is not None:
        return subprocess.CompletedProcess([], 0, "", ""), bad
    home = os.path.dirname(os.path.abspath(out))
    os.makedirs(home, exist_ok=True)
    with nvtools.scratch_dir("keep-", home) as keep:
        flags = scanned_flags(keep, extra=extra, nvcc_flags=nvcc_flags, lead=lead)
        with nvrtc_path.derived():             # --keep is nvcc's own: "nvrtc" reads as auto
            cp = nvtools.compile_cubin(src, out, extra=flags, **kw)
        runs, rest = nvtools.split_verbose(cp.stderr)
        texts: List[bytes] = []
        if seen is not None:
            seen.update(keep=keep, runs=runs, texts=texts)
        cp = subprocess.CompletedProcess(cp.args, cp.returncode, cp.stdout, rest)
        if cp.returncode != 0:
            if seen is not None:
                seen["failed_texts"] = _kept_texts(runs, keep)
            return cp, None
        ptx = []
        read, refusal = _cicc_inputs(runs, keep, ptx)
        refusal = refusal or _ptxas_refusal(runs, ptx) or _link_refusal(runs)
        if refusal is not None:
            return cp, refusal
        from .inline_sass.rewrite import (marker_loop_origin, marker_loops, reread_directive)
        for ii in read:
            try:
                with open(ii, "rb") as f:
                    text = f.read()
            except OSError:
                return cp, _scan_unavailable("nvcc kept no preprocessed device source", fix="")
            texts.append(text)
            again = reread_directive(text)
            if again is not None:
                return cp, _scan_unavailable(
                    f"nvcc kept {again} directives in its preprocessed device "
                    "source (a flag such as -Xcompiler -dD), which its device "
                    "compiler preprocesses again")
            if own_marker_offsets is not None:
                refusal = _own_markers_refusal(
                    marker_loops(text), src, own_marker_offsets, shown)
                if refusal is not None:
                    return cp, refusal
                continue
            where = marker_loop_origin(text)
            if where is not None:
                where = where or src
                return cp, _marker_twin_refusal(
                    shown(where) if shown else os.path.basename(where), traced=traced)
        return cp, None


# a line marker of preprocessed text, ``# LINE "FILE" FLAGS``: flag 1 enters an included file, 2 is
# back in its includer, and a marker without either renames or renumbers the current file
# (the quoted path's pattern is unrolled, so a 13 MB text of cub's headers scans in tens of ms, not 120)
_INCLUSION_MARKER = re.compile(rb'\n# (\d+) "([^"\\\n]*(?:\\.[^"\\\n]*)*)"((?: \d)*)\r?(?=\n|\Z)')


def _marker_path(quoted: bytes) -> str:
    """A line marker's file as the preprocessor built the path: it writes a backslash or a quote
    behind a backslash, and an unprintable byte as a backslash and three octal digits."""
    if b"\\" in quoted:
        quoted = re.sub(rb"\\([0-7]{3}|.)",
                        lambda m: bytes([int(m.group(1), 8) & 0xFF]) if len(m.group(1)) == 3 else m.group(1),
                        quoted)
    return quoted.decode("utf-8", "surrogateescape")


class ReadFile(NamedTuple):
    """One inclusion in a compile's preprocessed text (:func:`read_files`). ``path``: the included file
    as the preprocessor built its path (the directory it searched, then the name). ``includer``: the
    path of the file whose directive included it, as the preprocessor entered that file (never a
    ``#line`` name), or None for the command line. ``line``: the directive's line as the preprocessor
    counted it in the includer, the line before the marker that returns there; a ``#line`` in the
    includer moves that count away from the file's own lines. ``renames``: the ``(line, name)`` of
    each marker the preprocessor wrote in the includer before the inclusion, which
    include_origin.physical_line maps such a count back with."""
    path: str
    includer: Optional[str]
    line: Optional[int]
    renames: Tuple[Tuple[int, str], ...]


def read_files(preprocessed: bytes) -> Tuple[set, List[ReadFile]]:
    """What the preprocessor read to make ``preprocessed`` (a compile's ``<name>.cpp1.ii``), as its line
    markers say -> ``(the set of files a marker names, the inclusions)``. A file whose include guard
    already holds is not entered again, so that inclusion is not listed. A marker-shaped line inside a
    raw string is the program's own text, not a marker (:func:`_raw_spans`, the guess _redact_markers
    relies on too; a line that leads that guess astray could hide a marker from it)."""
    text = b"\n" + preprocessed
    spans = _raw_spans(text.decode("latin-1")) if b'R"' in text else []
    if spans:
        starts = [a for a, _ in spans]

        def outside(m) -> bool:
            k = bisect.bisect_right(starts, m.start() + 1) - 1
            return not (k >= 0 and m.start() + 1 < spans[k][1])
        markers = [m.groups() for m in _INCLUSION_MARKER.finditer(text) if outside(m)]
    else:
        markers = _INCLUSION_MARKER.findall(text)
    names: dict = {}
    files: set = set()
    found: list = []
    # each file entered and not yet left: [its path as entered, the markers written in it, its row]
    stack: list = []
    for number, raw, flags in markers:
        name = names.get(raw)
        if name is None:
            name = names[raw] = _marker_path(raw)
            if not name.startswith("<"):           # not <built-in> or <command-line>
                files.add(name)
        builtin = name[:1] == "<"
        kind = flags[:2]                           # the preprocessor writes flag 1 or 2 first
        if kind == b" 1":
            row = [name, stack[-1][0] if stack else None, None, tuple(stack[-1][1]) if stack else ()]
            found.append(row)
            stack.append([name, [], row])
        elif kind == b" 2" and len(stack) > 1:
            row = stack.pop()[2]
            if builtin:                            # back on the command line: nothing of the file's included it
                row[1], row[3] = None, ()
            else:
                row[2] = int(number) - 1
        elif stack:
            if not builtin:
                stack[-1][1].append((int(number), name))
        else:
            stack.append([name, [], None])
    return files, [ReadFile(*row) for row in found]


def _kept_texts(runs: List[str], keep: str) -> List[bytes]:
    """The preprocessed device text a compile that failed kept in ``keep``: what its device compiler
    was given, or, when nvcc stopped before it, every ``.cpp1.ii`` the preprocessor wrote there (the
    part it wrote before it stopped). Empty when it kept none."""
    read, _refusal = _cicc_inputs(runs, keep, [])
    if not read:
        try:
            read = sorted(os.path.join(keep, f) for f in os.listdir(keep) if f.endswith(".cpp1.ii"))
        except OSError:
            read = []
    texts = []
    for path in read:
        try:
            with open(path, "rb") as f:
                texts.append(f.read())
        except OSError:
            pass
    return texts


# the quoted path is as the preprocessor spells it: a backslash escapes the next character
_LINE_MARKER_RE = re.compile(r'^(#[ \t]+\d+[ \t]+)"((?:[^"\\\n]|\\.)*)"', re.M)
# a raw string's or a block comment's opening: no other literal or comment runs past its line, so only
# these can hold a marker-shaped line that is the program's own text
_SPAN_OPEN_RE = re.compile(r'R"(?P<delim>[^()\\\s]{0,16})\(|/\*')
_RAW_PREFIXES = ("R", "u8R", "uR", "UR", "LR")
# what may hold such an opening on its own line: a string or character literal, or a // comment
_ON_LINE_RE = re.compile(r'"(?:\\.|[^"\\\n])*"?|\'(?:\\.|[^\'\\\n])*\'?|//')


#: (nvcc path, mtime) -> the include directories that nvcc passes itself
_NVCC_INCLUDES: dict = {}


def nvcc_include_dirs() -> List[str]:
    """The real include directories that the nvcc nvtools runs passes itself (``nvcc --dryrun``'s
    INCLUDES), which hold the headers that compiler brings, a wrapper's real nvcc included; [] when
    nvcc cannot say. Read once per nvcc file; a run that names none is not kept, so it is asked again."""
    tool = nvtools.tool_path("nvcc")
    nvcc = tool if os.sep in tool else shutil.which(tool)
    try:
        key = (nvcc, os.stat(nvcc).st_mtime_ns) if nvcc else None
    except OSError:
        key = None
    if key is None:
        return []
    if key not in _NVCC_INCLUDES:
        try:
            p = subprocess.run([nvcc, "--dryrun", "-x", "cu", "-c", os.devnull, "-o", os.devnull],
                               capture_output=True, text=True, timeout=60)
            text = p.stdout + p.stderr
        except (OSError, subprocess.SubprocessError):
            text = ""
        m = re.search(r'^#\$ INCLUDES="([^"]*)"', text, re.M)
        dirs = [os.path.realpath(d) for d in re.findall(r"-I(\S+)", m.group(1))] if m else []
        dirs = [d for d in dirs if os.path.isdir(d)]
        if not dirs:
            return []                  # a failure is never stored
        _NVCC_INCLUDES[key] = dirs
    return list(_NVCC_INCLUDES[key])


def _toolkit_roots() -> List[str]:
    """Absolute toolkit and system-header directories a device preprocess stamps, for
    redaction."""
    roots = ["/usr/local/cuda", "/opt/cuda", "/usr/include", "/usr/lib"]
    roots += [d for d in (libraries.shipped_dir(),) if d]
    roots += [v for v in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")) if v]
    # The toolkit of the nvcc nvtools runs (CUDA_BIN's when it has one, else PATH's), by its
    # real path, and as nvcc spells its headers (the path it ran by, less "nvcc", then
    # ../targets/...) where no root covers that spelling yet. nvcc reads nvcc.profile beside
    # that path; a wrapper script has none, and its parent ($HOME for ~/bin/nvcc) is no root.
    tool = nvtools.tool_path("nvcc")
    nvcc = tool if os.sep in tool else shutil.which(tool)
    if nvcc and os.path.isfile(os.path.join(os.path.dirname(nvcc), "nvcc.profile")):
        roots.append(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))))
        here = nvcc[:-len(os.path.basename(nvcc))] + os.pardir
        if not any(here.startswith(r.rstrip(os.sep) + os.sep) for r in roots):
            roots.append(here)
    return roots


def _redact_markers(text: str) -> str:
    """Basename every GNU line marker's quoted path and touch nothing else: a literal root
    replace would corrupt source (``a/tmp`` -> ``a<path>``). The only redaction of returned
    source; a ``__FILE__`` path is left (a). A marker-shaped line inside a raw string
    or a block comment is the program's own text and stays as written (d)."""
    text = text or ""
    spans = _raw_and_comment_spans(text)
    starts = [a for a, _ in spans]

    def one(m):
        k = bisect.bisect_right(starts, m.start()) - 1
        if k >= 0 and m.start() < spans[k][1]:         # inside a raw string or a block comment
            return m.group(0)
        return f'{m.group(1)}"{os.path.basename(m.group(2)) or m.group(2)}"'
    return _LINE_MARKER_RE.sub(one, text)


def _hide_regions(text: str, hide: Callable[[str], Optional[str]]) -> str:
    """``text`` with each run of lines the markers give to a file that ``hide`` has a note for, from
    the marker that names it to the next marker naming another file, replaced by that one note, or by
    nothing when the run is blank. The marker that opens a run stays, so a reader still sees which
    file each part came from, and the markers inside it, which only renumber its lines, go.

    Every marker-shaped line counts as a marker here, unlike in :func:`_redact_markers`. The scan
    that tells a raw string's text from a marker is a guess that a person's own line can lead
    astray (a quote after a digit, then ``/*``), and one marker it skipped left a hidden file's text
    in. The price is that a raw string of the person's own that holds marker-shaped lines may lose
    lines of their own text to a note."""
    out, pos, path, note, said = [], 0, None, None, False

    def run(chunk: str) -> str:
        nonlocal said
        if note is None:
            return chunk
        if said or not chunk.strip():
            return ""
        said = True
        return note + "\n"
    for m in _LINE_MARKER_RE.finditer(text):
        end = text.find("\n", m.start())
        end = len(text) if end < 0 else end + 1
        out.append(run(text[pos:m.start()]))
        if note is None or m.group(2) != path:
            out.append(text[m.start():end])
            path, note, said = m.group(2), hide(re.sub(r"\\(.)", r"\1", m.group(2))), False
        pos = end
    return "".join(out + [run(text[pos:])])


def _raw_and_comment_spans(text: str) -> List[Tuple[int, int]]:
    """``[start, end)`` of each raw string and block comment in ``text``, in order: an opening
    counts when no string or character literal (a digit separator is none) or // comment on its
    line, after the span before it, holds it."""
    spans: List[Tuple[int, int]] = []
    pos = 0
    for m in _SPAN_OPEN_RE.finditer(text):
        delim, at = m.group("delim"), m.start()
        if delim is not None:          # back over its encoding prefix, which must be the whole identifier
            while at > 0 and (text[at - 1].isalnum() or text[at - 1] in "_$"):
                at -= 1
            if text[at:m.start() + 1] not in _RAW_PREFIXES:
                continue
        if at < pos or _held_on_its_line(text, max(text.rfind("\n", 0, at) + 1, pos), at):
            continue
        close = text.find("*/" if delim is None else ")" + delim + '"', m.end())
        if close < 0 and delim is not None:
            continue                   # no raw string: the compile refuses it
        pos = len(text) if close < 0 else close + (2 if delim is None else len(delim) + 2)
        spans.append((at, pos))
    return spans


_RAW_OPEN_RE = re.compile(r'R"(?P<delim>[^()\\\s]{0,16})\(')


def _raw_spans(text: str) -> List[Tuple[int, int]]:
    """``[start, end)`` of each raw string in preprocessed ``text``, in order, as
    :func:`_raw_and_comment_spans` finds them: the preprocessor drops comments, so only raw strings
    remain, and each ``R"`` is found by a plain search rather than a scan of the whole text."""
    spans: List[Tuple[int, int]] = []
    pos, i = 0, text.find('R"')
    while i >= 0:
        m = _RAW_OPEN_RE.match(text, i)
        if m is not None and i >= pos:
            at = i
            while at > 0 and (text[at - 1].isalnum() or text[at - 1] in "_$"):
                at -= 1
            delim = m.group("delim")
            if text[at:i + 1] in _RAW_PREFIXES and not _held_on_its_line(
                    text, max(text.rfind("\n", 0, at) + 1, pos), at):
                close = text.find(")" + delim + '"', m.end())
                if close >= 0:
                    pos = close + len(delim) + 2
                    spans.append((at, pos))
        i = text.find('R"', max(i + 1, pos))
    return spans


def _held_on_its_line(text: str, lo: int, at: int) -> bool:
    """Does a string or character literal or a // comment that starts in ``text[lo:at]`` hold
    offset ``at``?"""
    from .inline_sass.syntax import is_digit_separator
    while (t := _ON_LINE_RE.search(text, lo, at)) is not None:
        if t.group()[0] == "'" and is_digit_separator(text, t.start()):
            lo = t.start() + 1
        elif t.group() == "//" or _ON_LINE_RE.match(text, t.start()).end() > at:
            return True
        else:
            lo = t.end()
    return False


def _redact_paths(text: str, roots) -> str:
    """Strip host paths from diagnostics (not code): the marker pass, then each root in
    ``roots`` replaced with ``<path>``."""
    text = _redact_markers(text)
    for r in sorted({r for r in (roots or ()) if r}, key=len, reverse=True):
        text = text.replace(r, "<path>")
    return text


def preprocessed_device_source(src_path: str, *, out: str, arch: str = "sm_89",
                               nvcc_flags: Optional[List[str]] = None,
                               define_tokens: Optional[List[str]] = None,
                               include_dirs: Optional[List[str]] = None,
                               raw_sink: Optional[List[str]] = None,
                               quote: Optional[Callable[[str], str]] = None,
                               hide: Optional[Callable[[str], Optional[str]]] = None,
                               **kw) -> Tuple[str, Optional[dict]]:
    """The device-side preprocessed source nvcc keeps for ``src_path`` with
    ``define_tokens`` -> ``(text, None)`` or ``("", refusal)``: the defines read view, the
    value trace's keep-dir machinery without the marker scan, so a reader sees exactly which
    branches survived for this arch and define set.

    Defines use the build's own ``-D`` channel (``verify._apply_defines``). Every
    header-search directory faces ``_header_search_refusal`` before nvcc is spawned (a
    stored directory with ``$()`` would run a host command), and so does the source's own path
    (``nvtools.shell_live_path``), which a workspace pack's import can lay. The kept ``.ii`` is read
    whatever cicc's exit code, since a branch cicc rejects still preprocessed; only a missing
    ``.ii`` refuses. No absolute host path leaves (:func:`_redact_paths`), refusals
    included. ``quote`` puts the source lines back under the compiler's messages, before the
    paths go, and ``hide`` names the files whose text the reader may not see, with the note that
    stands for it (:func:`_hide_regions`; serve/preprocess_ops.py). The keep dir is this call's
    own and is removed, by the serve too when it kills the worker mid-compile
    (nvtools.scratch_dir)."""
    from . import verify
    home = os.path.dirname(os.path.abspath(out))
    os.makedirs(home, exist_ok=True)
    with nvtools.scratch_dir("pp-", home) as keep:
        src_abs = os.path.abspath(src_path)
        roots = [keep, home, os.path.dirname(src_abs), src_abs,
                 tempfile.gettempdir(), *(str(d) for d in (include_dirs or [])),
                 *_toolkit_roots()]
        flags = list(verify._apply_defines(nvcc_flags, define_tokens))
        flags += [a for d in include_dirs or [] for a in ("-I", str(d))]
        bad = _header_search_refusal(flags, shown=lambda v: _redact_paths(v, roots))
        if bad is not None:
            return "", bad
        unsafe = nvtools.shell_live_path(src_path, keep, out)
        if unsafe is not None:              # a name a workspace pack laid can hold one
            return "", _unsupported("nvcc could not preprocess the source: " + unsafe, code="preprocess_failed")
        with nvrtc_path.derived():             # --keep is nvcc's own: "nvrtc" reads as auto
            cp = nvtools.compile_cubin(src_path, out, arch=arch, extra=flags + [
                "--keep", "--keep-dir", keep, "--verbose"], **kw)
        runs, rest = nvtools.split_verbose(cp.stderr)
        # the .ii survives a cicc failure; --verbose names it before cicc runs
        read, refusal = _cicc_inputs(runs, keep)
        texts: List[str] = []
        for ii in read:
            try:
                with open(ii, "rb") as f:
                    texts.append(f.read().decode("utf-8", "replace"))
            except OSError:
                continue
        if texts:
            joined = "\n".join(texts)
            # internal callers get raw markers; returned code is marker-redacted only
            if raw_sink is not None:
                raw_sink.append(joined)
            return _redact_markers(_hide_regions(joined, hide) if hide is not None else joined), None
        said = quote(rest or "") if quote is not None else rest or ""
        why = _redact_paths(said.strip(), roots) or (
            refusal and _redact_paths(refusal.get("reason", ""), roots)) or \
            "nvcc kept no preprocessed device source"
        return "", _unsupported(
            "nvcc could not preprocess the source with this define set: " + why,
            code="preprocess_failed")


def _own_markers_refusal(loops, src: str, offsets, shown=None) -> Optional[dict]:
    """The refusal when the compiled text of a block trace's SASS twin holds a marker loop
    its rewrite did not write (another file, offset, or a repeat), or None: the patch
    replaces exactly its own loops, and any other would reach the GPU and fault it."""
    home = os.path.realpath(src)
    allowed = {int(o) for o in offsets}
    for reading in loops:
        seen = set()
        for origin, off in reading:
            if (origin and os.path.realpath(origin) == home
                    and off in allowed and off not in seen):
                seen.add(off)
                continue
            where = origin or src
            where = shown(where) if shown else os.path.basename(where)
            return _unsupported(
                f"The SASS twin this block trace compiles holds a marker loop its rewrite did "
                f"not write ({where}, id offset {off}): a marker twin a failed inline SASS build "
                "left on disk, whose misaligned stores fault the GPU. Rebuild that file (or "
                "restore its source), then trace again.", code="marker_twin_not_runnable")
    return None


def _marker_twin_refusal(where: str, traced: Optional[str] = None) -> dict:
    """The value trace never compiles the marker twin: its misaligned marker stores fault
    the GPU. Asked of the exact text compiled, since another process's pre-pass rewrites
    the source in place.

    ``traced``: the kernel a value trace instruments alone. Its split blanks every other
    kernel's body, so a block of another kernel never reaches this text; one that does sits
    where this kernel's code can reach it, and the refusal says so."""
    if traced is not None:
        return _unsupported(
            f"The source this trace of {traced!r} would compile ({where}) still holds a __sass__ "
            "block's marker loop, whose misaligned stores fault the GPU. The value trace keeps "
            f"no kernel body but that of {traced!r}, so the block is in {traced!r} itself, in a "
            "__device__ function the compile reads, or in a file its unit includes (a "
            "device-side launch keeps every kernel's body); a kernel that reaches no block "
            "traces as written. Trace a kernel's blocks with 'scope': 'block' (their inputs and "
            "outputs against each block's 'else'). If this build holds no __sass__ block, a "
            "failed inline SASS build left the twin on disk: rebuild the kernel, then trace "
            "again.",
            code="marker_twin_not_runnable")
    return _unsupported(
        f"The source this trace would compile ({where}) holds the marker loops of a __sass__ "
        "build, whose misaligned stores fault the GPU: rebuild the kernel, then trace it "
        "again. To trace an inline SASS build, send 'scope': 'block': each block's inputs and "
        "outputs against its 'else'.",
        code="marker_twin_not_runnable")

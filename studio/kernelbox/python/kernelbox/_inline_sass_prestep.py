"""The inline-SASS pre-step: the hook a KernelSession consults before NVRTC
(studio/kernelscope/docs/INLINE_SASS_CONTRACT.md, D14).

A source with `__sass__(binders) { rows }` blocks is built by the kernelscope engine through the
declared inline SASS compiler (no kernelbox -> kernelscope import, docs/PUBLIC_API.md).
The marker is the request: such a source has one correct build, so it is auto-detected; an opt-in
flag, once forgotten, would build a different kernel that still looks fine. Opt out with
KBOX_INLINE_SASS=0 or inline_sass=False. Once the pre-step owns a source every refusal ends the
build: unprocessed blocks never reach a compiler. Start at `inline_sass_hook`."""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import subprocess
import tempfile
import time

from . import nvrtc
from ._display import _CYAN, _GREEN, _YELLOW, _log
from ._kscope_cli import InlineSassError, inline_sass_cli, run_kscope_cli
from kerneltools.operator_lines import without_operator_lines

# `foo__sass__(` is another identifier, hence the lookbehind (contract §3.2). A ``__clk__`` block, or
# ``__print_cycles__`` by its first name (studio/kernelscope/docs/INLINE_SASS.md §24), becomes two __sass__
# blocks, so it takes the same build; its parentheses are optional.
_INLINE_SASS_TOKEN = re.compile(r"(?<![A-Za-z0-9_])(?:__sass__\s*\(|__(?:clk|print_cycles)__\s*[({])")

# ``__mark__`` / ``__trace__`` (studio/kernelscope/docs/INLINE_SASS.md §15) are not C++: the rewriter
# makes each ``((void)0)``, which two macros give NVRTC exactly, so a source with only these
# needs no engine.
_BLANK_CALL_TOKEN = re.compile(r"(?<![A-Za-z0-9_])__(?:mark|trace)__\s*\(")
_BLANK_CALL_DEFINES = {"__mark__(name)": "((void)0)",
                       "__trace__(...)": "((void)0)"}

# ``__ref__ { A } else { B }`` (studio/kernelscope/docs/INLINE_SASS.md §25) is a kernel and its reference in
# one source, which KernelScope builds as a pair. The CLI builds B with a __sass__ block in the source;
# without one it builds nothing, and NVRTC cannot read the block.
_REF_BLOCK_TOKEN = re.compile(r"(?<![A-Za-z0-9_])__ref__\s*\{")

_INLINE_SASS_DEFAULT_TIMEOUT_S = 300.0

_MODE_ENV = "KBOX_INLINE_SASS_MODE"


def inline_sass_hook(override=None, math_flags=None):
    """The pre-compile hook a ``KernelSession`` consults before NVRTC; None when switched off.
    ``override`` is ``watch_file(inline_sass=...)``: False off, True on, None reads
    ``KBOX_INLINE_SASS`` on every call. ``math_flags``: the session's math switches (None:
    fast math), which both builds get; ``hook.math_flags`` names them to the session."""
    if override is False:
        return None
    flags = nvrtc._math_opts(math_flags)

    def hook(source, kernel_path, defines):
        if not _inline_sass_enabled(override):
            return None                      # opted out: NVRTC sees the source
        if _has_ref_blocks(source) and not _has_inline_sass(source):
            raise InlineSassError(
                f"{kernel_path or '<inline source>'} has __ref__ blocks, which KernelScope builds as a "
                "kernel and its reference (propose_version or recompile). KernelBox builds a __ref__ "
                "source only with a __sass__ block in it: build it in KernelScope, or keep the else "
                "branches' code alone.", code="unavailable")
        if _has_inline_sass(source):
            return _inline_sass_build(source, kernel_path=kernel_path, defines=defines,
                                      math_flags=flags)
        if _has_blank_calls(source):         # __mark__ / __trace__ only
            return _blank_calls_build(source, kernel_path, defines, flags)
        return None                          # no block: the ordinary path

    hook.math_flags = flags
    # whether the hook builds this source itself, in another process, rather than leave it to NVRTC
    hook.prebuilds = lambda source: _inline_sass_enabled(override) and (
        _has_inline_sass(source) or _has_blank_calls(source))
    return hook


def _inline_sass_enabled(override=None):
    """Read per call, so a long-lived session cannot pin a stale answer."""
    if override is not None:
        return bool(override)
    val = os.environ.get("KBOX_INLINE_SASS")
    return val is None or val.strip().lower() not in ("0", "off", "no", "false", "none", "")


def _source_text(source):
    return source if isinstance(source, str) else bytes(source).decode("utf-8", "replace")


def _has_inline_sass(source):
    return _INLINE_SASS_TOKEN.search(_code_text(_source_text(source))) is not None


def _has_ref_blocks(source):
    return _REF_BLOCK_TOKEN.search(_code_text(_source_text(source))) is not None


def _has_blank_calls(source):
    return _BLANK_CALL_TOKEN.search(_code_text(_source_text(source))) is not None


_SKIPPED_START = re.compile(r"//|/\*|[\"']|^[ \t]*#", re.M)


_HEX = set("0123456789abcdefABCDEF")
# the whole word before the quote, as rewrite.Scanner._raw_prefix_at reads it: COLOR"x" is no raw string
_RAW_PREFIXES = ("R", "uR", "u8R", "UR", "LR")


def _word_before(text, k, also="_"):
    """The identifier that ends at ``k``, however long (a 64-character window lost a
    long hex literal's start). ``also="_'."`` reads a number back over its earlier separators and its point, as
    lineinfo_split.inline_sass.syntax.is_digit_separator does (0x12'AB'CD)."""
    j = k
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] in also):
        j -= 1
    return text[j:k]


def _code_text(text):
    """``text`` with its comments, string and character literals and preprocessor lines blanked to spaces, as
    KernelScope's scanner skips them (lineinfo_split.inline_sass.rewrite.Scanner): a ``__clk__ {`` in a comment
    is not a block, and ``__clk__ /* t */ {`` is one."""
    out, i, n = [], 0, len(text)
    while True:
        m = _SKIPPED_START.search(text, i)
        if m is None:
            out.append(text[i:])
            return "".join(out)
        k = m.start()
        tok = m.group(0)
        if tok == "//":
            end = text.find("\n", k)
        elif tok == "/*":
            end = text.find("*/", k + 2)
            end = -1 if end < 0 else end + 2
        elif tok.endswith("#"):
            end = k
            while True:                                # a line continuation keeps the directive going
                end = text.find("\n", end)
                if end < 0 or text[end - 1:end] != "\\" and text[end - 2:end] != "\\\r":
                    break
                end += 1
        elif tok == "'" and _word_before(text, k, "_'.")[:1].isdigit() and text[k + 1:k + 2] in _HEX:
            out.append(text[i:k + 1])                  # a C++14 digit separator, 1'000, never L'a'
            i = k + 1
            continue
        elif tok == '"' and _word_before(text, k) in _RAW_PREFIXES:
            paren = text.find("(", k)
            delim = text[k + 1:paren] if paren >= 0 else ""
            close = -1 if paren < 0 else text.find(")" + delim + '"', paren)
            end = -1 if close < 0 else close + len(delim) + 2
        else:
            end = k + 1
            while end < n and text[end] not in (tok, "\n"):
                end += 2 if text[end] == "\\" else 1
            end = min(end + 1, n)
        end = n if end < 0 else end
        out.append(text[i:k])
        out.append("".join(ch if ch == "\n" else " " for ch in text[k:end]))
        i = end


def _stem(kernel_path):
    return os.path.splitext(os.path.basename(kernel_path))[0] if kernel_path else "kernel"


def _blank_calls_build(source, kernel_path, defines, math_flags=None):
    """NVRTC with the two macros that make each ``__mark__`` / ``__trace__`` ``((void)0)``. The
    define header resets ``#line``. Returns a cubin; raises when NVRTC hands back PTX."""
    code, is_cubin = nvrtc._compile_to_cubin(_source_text(source), _stem(kernel_path),
                                              defines={**_BLANK_CALL_DEFINES, **(defines or {})},
                                              source_path=kernel_path, math_flags=math_flags)
    if not is_cubin:
        raise InlineSassError(
            f"{kernel_path or '<inline source>'}: NVRTC produced PTX, not a "
            "cubin, for a source with __mark__/__trace__ calls; the pre-step "
            "hands the session a cubin only. Build for a real sm_ arch.",
            code="unavailable")
    return code


#: process id -> that process's own scratch directory (_inline_sass_workdir), so a forked child makes its own
_WORKDIRS = {}


def _changeable_by_others(path):
    """Why another user could change what the directory ``path`` (absolute, with no link in it) holds, or None: it
    is another user's or others can write it, or others can write a folder above it without the sticky bit, which
    would let them rename the directory away and put their own. A folder above that another account owns, such as
    a disk mounted by the box's administrator, is accepted: that account could rename it, but it administers the
    box anyway."""
    st = os.stat(path)
    if st.st_uid != os.getuid():
        return "is another user's"
    if st.st_mode & 0o002:
        return "is writable by others"
    folder = path
    while folder != os.path.dirname(folder):
        folder = os.path.dirname(folder)
        st = os.stat(folder)
        if st.st_mode & 0o002 and not st.st_mode & stat.S_ISVTX:
            return f"lies under {folder!r}, which others can write"
    return None


def _inline_sass_workdir():
    """Where a build writes the source it compiles, its cubin and its report, kept after the run so a refusal
    can be read: a new private directory (mode 0700) made once per process, so another user can neither plant a
    file there nor read one. ``KBOX_INLINE_SASS_WORKDIR`` overrides it with a directory of this user's that no one
    else can change (_changeable_by_others), named by a path whose last part is not a link; any other is refused.
    The path is used resolved, so a link above it that someone retargets later does not move the build."""
    override = os.environ.get("KBOX_INLINE_SASS_WORKDIR")
    if override:
        d = os.path.abspath(override)
        os.makedirs(d, mode=0o700, exist_ok=True)
        real = os.path.realpath(d)
        problem = "is a link" if os.path.islink(d) else _changeable_by_others(real)
        if problem:
            raise InlineSassError(
                f"KBOX_INLINE_SASS_WORKDIR={override!r} {problem}, so a build there could read a file someone "
                "else planted. Name a directory of your own, not a link, under no folder others can write "
                "without the sticky bit, or unset it for a private one per process.",
                code="unavailable")
        return real
    pid = os.getpid()
    if pid not in _WORKDIRS:
        made = tempfile.mkdtemp(prefix="kbox_inline_sass_")
        if _WORKDIRS.setdefault(pid, made) != made:
            os.rmdir(made)                  # another thread made this process's first
    return _WORKDIRS[pid]


def _inline_sass_tail(text, limit=1200):
    text = (text or "").strip()
    return text if len(text) <= limit else "...[truncated]\n" + text[-limit:]


def _inline_sass_arch():
    """The NVRTC target override first (all a GPU-less host has), then the live device."""
    try:
        return nvrtc._get_sm_arch()
    except Exception as exc:
        raise InlineSassError(
            "inline SASS needs a target arch and none could be read "
            f"({type(exc).__name__}: {exc}). Set KBOX_NVRTC_TARGET_ARCH "
            "(e.g. sm_120a) — the CLI's --arch selects the schema, the "
            "scheduler bundle and the regcount growth law.",
            code="unavailable") from exc


def _inline_sass_mode():
    """``(preset, the variable that set it)``: the global level of the build's scheduling preset
    (rsi_core.sched_presets), ``KBOX_INLINE_SASS_MODE`` before ``KG_SCHED_DEFAULT``, else the built-in
    default with None. It takes a preset with no lowering, an old name included, by its new name; a
    block's ``sched(...)`` still overrides it, lowerings included. A bad value refuses before the CLI
    runs, naming the variable; it never falls through to the next one."""
    from rsi_core import sched_presets as sp
    offered = sp.spellings(lowerings=False)          # the products' presets with no lowering
    for name, raw in ((_MODE_ENV, os.environ.get("KBOX_INLINE_SASS_MODE")),
                      (sp.ENV, os.environ.get(sp.ENV))):
        raw = (raw or "").strip()
        if not raw:
            continue
        try:
            try:
                sched = sp.parse(raw, where=name)
            except sp.SchedSpellingError:
                sp.parse(raw, allowed=offered, where=name)    # the refusal, naming what is offered
                raise
            sp.check_global(sched, where=f"the global default ({name}={raw!r})")
            sp.parse(raw, allowed=offered, where=name)        # a sass-isa-only preset (ultraslow)
        except sp.SchedSpellingError as exc:
            raise InlineSassError(str(exc), code="unavailable") from None
        # the name as typed: lineinfo-split reports the new one and keeps an old one as spelled, and a
        # lineinfo-split older than the presets still knows an old one
        return raw, name
    return sp.DEFAULT, None


def _refuse_unbuildable(defines):
    """The builds the CLI cannot make as asked: refused before anything runs. ``-G`` follows
    ``KBOX_DEBUG_COMPILE``, read per call: the sanitizer and NCU set it for the subprocess they spawn."""
    if nvrtc._parse_truthy_env(os.environ.get("KBOX_DEBUG_COMPILE")):    # NVRTC's own -G rule
        raise InlineSassError(
            "inline SASS refuses a debug (-G) build: debug codegen reorders "
            "and duplicates the marker loops, and the CLI has no -G mode. "
            "KBOX_DEBUG_COMPILE is set in this process — kbox's sanitizer "
            "and NCU diagnostics set it for their re-run subprocess. Clear "
            "it, or drop the __sass__ block.",
            code="unavailable")
    if defines:
        raise InlineSassError(
            "inline SASS and `defines` cannot be combined yet: iterate's "
            "defines become an NVRTC `-D` header, and the "
            "inline SASS compiler has no --define flag, so the "
            f"kernel would be built without {sorted(defines)}. Bake the "
            "values into the source, or drop the __sass__ block.",
            code="unavailable")


def _inline_sass_build(source, *, kernel_path=None, defines=None, timeout_s=None,
                       math_flags=None):
    """Build one `__sass__` source through the CLI with ``math_flags`` (None: fast math),
    passed as ``--nvcc-flag``s whatever the CLI's own default; every failure raises
    ``InlineSassError`` in the CLI's own words."""
    _refuse_unbuildable(defines)
    workdir = _inline_sass_workdir()
    arch = _inline_sass_arch()
    preset, setting = _inline_sass_mode()
    argv, env_extra, how = inline_sass_cli()
    if timeout_s is None:
        # read here, not through knobs.env_float: core's env registry scans literal reads per file
        try:
            timeout_s = float(os.environ.get("KBOX_INLINE_SASS_TIMEOUT_S")
                              or _INLINE_SASS_DEFAULT_TIMEOUT_S)
        except ValueError:
            timeout_s = _INLINE_SASS_DEFAULT_TIMEOUT_S
    # the exact text this session read (an editor mid-save must not change what is compiled); the
    # previous build's outputs must never pass for this one's
    stem = os.path.join(workdir, _stem(kernel_path) + ".inline_sass")
    source_path, cubin_path, report_path = stem + ".cu", stem + ".cubin", stem + ".json"
    with open(source_path, "w") as f:
        f.write(_source_text(source))
    for stale in (cubin_path, report_path):
        with contextlib.suppress(OSError):
            os.remove(stale)
    # the CLI gets a mode only when a setting chose one, and the setting's name, so its report says
    # the global level and which variable (not a request); with none it resolves its own default
    mode = ["--mode", preset, "--mode-via", setting] if setting else []
    subargs = ["inline-sass", source_path, "--arch", arch,
               *mode, "-o", cubin_path, "--json", report_path]
    subargs += [f"--nvcc-flag={f}" for f in nvrtc._math_opts(math_flags)]
    cmd = [*argv, *subargs]
    origin = kernel_path or "<inline source>"
    _log(f"inline SASS: {os.path.basename(str(origin))} -> {arch} "
         f"({preset} from {setting or 'the default'}, via {how})", _CYAN)

    t0 = time.monotonic()
    try:
        proc = run_kscope_cli(subargs, resolved=(argv, env_extra, how),
                              cwd=workdir, timeout_s=timeout_s)
        if proc.returncode == 2 and _predates_mode_via(cmd, proc.stderr):
            # a lineinfo-split older than --mode-via (one on PATH from another checkout) still builds
            # under the same preset: only its report's source is lost, so say so and run it without
            _log(f"inline SASS: {cmd[0]} ({how}) predates --mode-via, so its report will not name "
                 f"{setting} as the source of {preset}", _CYAN)
            subargs = [a for i, a in enumerate(subargs)
                       if a != "--mode-via" and (i == 0 or subargs[i - 1] != "--mode-via")]
            cmd = [*argv, *subargs]      # what the refusals below print is what ran
            proc = run_kscope_cli(subargs, resolved=(argv, env_extra, how),
                                  cwd=workdir, timeout_s=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise InlineSassError(
            f"inline SASS timed out after {timeout_s:.0f}s: {' '.join(cmd)}. "
            "Raise KBOX_INLINE_SASS_TIMEOUT_S if the scheduler bundle is "
            "still loading cold.",
            code="unavailable") from exc
    except OSError as exc:
        raise InlineSassError(
            f"inline SASS could not run {cmd[0]!r} ({how}): {exc}",
            code="unavailable") from exc
    took_ms = (time.monotonic() - t0) * 1000

    report = None
    with contextlib.suppress(OSError, ValueError), open(report_path) as f:
        report = json.load(f)
    if proc.returncode != 0:
        raise _inline_sass_refusal(proc, report, report_path, origin)
    cubin = _read_built_cubin(cubin_path, origin, proc, report)
    _log_build_pass(report, took_ms, report_path)
    return cubin


def _predates_mode_via(cmd, stderr):
    """argparse's refusal of --mode-via, the one flag this KernelBox adds that an older lineinfo-split
    lacks: only when this command passed it, and only from argparse's own "unrecognized arguments:"
    line (a usage line naming --mode-via, or another argument's value holding the text, is not one)."""
    if "--mode-via" not in cmd:
        return False
    for line in (stderr or "").splitlines():
        _head, sep, rest = line.partition("unrecognized arguments:")
        if sep and "--mode-via" in rest.split():
            return True
    return False


def _read_built_cubin(path, origin, proc, report):
    if not os.path.isfile(path):
        raise InlineSassError(
            f"inline SASS reported success for {origin} but wrote no cubin "
            f"to {path}. The CLI's output:\n"
            f"{_inline_sass_tail(proc.stdout)}",
            code="broken", report=report)
    with open(path, "rb") as f:
        cubin = f.read()
    if cubin[:4] != b"\x7fELF":
        raise InlineSassError(
            f"inline SASS wrote {len(cubin)} bytes to {path} that are "
            "not an ELF cubin; refusing to load them",
            code="broken", report=report)
    return cubin


def _log_build_pass(report, took_ms, report_path):
    summary = ""
    if isinstance(report, dict):
        n = len(report.get("instances") or ())
        sha_b = (report.get("sha_b") or "")[:12]
        summary = f", {n} instance(s)" + (f", cubin {sha_b}" if sha_b else "")
    _log(f"inline SASS: PASS in {took_ms:.0f}ms{summary} "
         f"(report {report_path})", _GREEN)
    for warning in (report or {}).get("warnings") or ():
        _log(f"  inline SASS warning: {warning}", _YELLOW)


def _inline_sass_refusal(proc, report, report_path, origin):
    """A non-zero CLI exit as one ``InlineSassError``: the report's
    code/reason, else stderr, else stdout. Exits other than contract §10's 0/1/2 are a broken CLI,
    not a verdict."""
    code = {1: "refused", 2: "unavailable"}.get(proc.returncode, "broken")
    words = ""
    if isinstance(report, dict):
        words = "{}: {}".format(report.get("code") or "REFUSED",
                                (report.get("reason") or "").strip())
    if not words.strip(" :"):
        # Its scheduler operator lines go to our stderr, never into the refusal.
        words = (_inline_sass_tail(without_operator_lines(proc.stderr))
                 or _inline_sass_tail(proc.stdout))
    detail = "" if proc.returncode in (0, 1, 2) else (
        f" (exit {proc.returncode} is outside the CLI's documented "
        "0/1/2 contract)")
    lines = [f"inline SASS refused {origin}{detail}: {words}"]
    if os.path.isfile(report_path):
        lines.append(f"  full report: {report_path}")
    lines.append(
        "  the source was NOT compiled as plain CUDA — a __sass__ block "
        "only builds through the engine. Fix the block, or set "
        "KBOX_INLINE_SASS=0 to send the raw source to NVRTC.")
    return InlineSassError("\n".join(lines), code=code, report=report)

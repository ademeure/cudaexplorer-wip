"""The read-only preprocessed-source view (``POST /api/source_preprocessed``).

Returns the artifact's current source after the C preprocessor ran with the
define set the build resolves: nvcc's kept device ``<name>.cpp1.ii`` via the
value trace's keep-dir scan (``trace_scan.preprocessed_device_source``). Nothing
is compiled into the artifact and no hash moves. Defines resolve as a recompile
resolves them: request ``defines`` > the stored launch-spec build record > none,
reported as ``defines``/``defines_from``. The text rides the MCP binding's
``max_bytes`` cap like any large read. On a person's serve each run of lines from
a header under a root only the studio's owner reads is one line naming it
(:func:`_hidden_text`).
"""
from __future__ import annotations

import os
import re
import time
from typing import List, Optional, Set, Tuple

from .. import library_sources, nofollow, nvtools, requote, versions
from ..clang_setup import validate_defines
from . import launch_spec as _ls
from . import plan_build_defines
from .nvcc_policy import validate_flags
from .patches import _artifact_known, _find_source
from .validate import _MAX_BODY, _OpConfig, _ms, _req_name, refuse, unknown_keys

# ``defines`` overrides the stored set with the {NAME: value} sugar, as recompile's does
SOURCE_PREPROCESSED_KEYS = frozenset({"name", "defines"})


# The excluded-region map behind the viewer's #if dimming. The .cpp1.ii keeps
# line alignment (directives, dead branches and comment lines come out blank;
# ``# N "file"`` markers resync), so cpp itself says which original lines
# produced output; no condition is evaluated here. Producing nothing is not
# dead (a taken branch of only #defines emits nothing too), so a branch dims only
# when cpp kept none of its lines and a line it owns directly would emit code.
# Dimming is a visual aid, never a gate. Known mis-dims: keywords split by a
# backslash-newline, a live branch whose only code is an empty-macro expansion,
# and any ``#line`` remap in the source, which disables dimming.

# inter-token whitespace cpp accepts around ``#`` (not newline)
_WS = r"[ \t\f\v]"
_PP_DIRECTIVE = re.compile(
    r"^%s*#%s*(if|ifdef|ifndef|elif|else|endif)\b" % (_WS, _WS))
_PP_ANY = re.compile(r"^%s*#" % _WS)
# a ``#line`` remap (or ``# <n> "file"``) in the source: the .ii numbers no
# longer map to the editor's lines, so dimming bails
_PP_LINE_REMAP = re.compile(r'^%s*#%s*(?:line%s|\d)' % (_WS, _WS, _WS))
# a cpp linemarker ``# <line> "<file>" [flags]``
_PP_LINEMARK = re.compile(r'^#[ \t]+(\d+)[ \t]+"((?:[^"\\]|\\.)*)"')


def _strip_comments(src_text: str) -> str:
    """``src_text`` with comments blanked (line breaks kept, literals intact),
    so directive and code detection never fire inside a comment or literal."""
    out: List[str] = []
    i, n = 0, len(src_text)
    state = None                 # None | 'line' | 'block' | 'str' | 'char'
    while i < n:
        c = src_text[i]
        nxt = src_text[i + 1] if i + 1 < n else ""
        if state is None:
            if c == "/" and nxt == "/":
                state = "line"; out.append("  "); i += 2; continue
            if c == "/" and nxt == "*":
                state = "block"; out.append("  "); i += 2; continue
            if c == '"':
                state = "str"; out.append(c); i += 1; continue
            if c == "'":
                # inside a number (1'024, 0xF'FF) it is a digit separator, not a char literal
                # (u8'a' is one: its token starts with a letter)
                j = i
                while j > 0 and (src_text[j - 1].isalnum() or src_text[j - 1] in "_.'"):
                    j -= 1
                if not (j < i and src_text[j].isdigit()):
                    state = "char"
                out.append(c); i += 1; continue
            out.append(c); i += 1; continue
        if state == "line":
            # a backslash-newline continues the // comment: keep the newline,
            # blank the continuation
            if c == "\\" and nxt == "\n":
                out.append(" \n"); i += 2; continue
            if c == "\n":
                state = None; out.append("\n"); i += 1; continue
            out.append("\t" if c == "\t" else " "); i += 1; continue
        if state == "block":
            if c == "*" and nxt == "/":
                state = None; out.append("  "); i += 2; continue
            out.append("\n" if c == "\n" else " "); i += 1; continue
        out.append(c)
        if c == "\\" and nxt:
            out.append(nxt); i += 2; continue
        if (state == "str" and c == '"') or (state == "char" and c == "'"):
            state = None
        i += 1
    return "".join(out)


def _logical_lines(stripped: str):
    """``(first, last, joined)`` per logical line (continuations joined), with
    its 1-based physical span."""
    phys = stripped.split("\n")
    n = len(phys)
    i = 0
    while i < n:
        last = i
        parts = []
        while last < n - 1 and phys[last].endswith("\\"):
            parts.append(phys[last][:-1])
            last += 1
        parts.append(phys[last])
        yield i + 1, last + 1, "".join(parts)
        i = last + 1


def _line_kinds(stripped: str) -> dict:
    """Per 1-based line: "directive" (every physical line of a continued
    directive), "emit" (real code tokens) or "blank"."""
    kinds = {}
    for first, last, joined in _logical_lines(stripped):
        if not joined.strip():
            k = "blank"
        elif _PP_ANY.match(joined):
            k = "directive"
        else:
            k = "emit"
        for ln in range(first, last + 1):
            kinds[ln] = k
    return kinds


def _source_remaps_lines(stripped: str) -> bool:
    """Whether the source has a ``#line`` remap, even one spliced across lines."""
    return any(_PP_LINE_REMAP.match(joined)
               for _first, _last, joined in _logical_lines(stripped))


def _active_source_lines(ii_text: str, src_path: str) -> Set[int]:
    """1-based lines of ``src_path`` that produced non-blank output, from cpp's
    linemarkers. The file matches by resolved path, so a header sharing the
    source's basename is never attributed to it."""
    from ..toolbox import visible_path
    target = os.path.realpath(src_path)
    active: Set[int] = set()
    cur_is_target = False
    line = 0
    seen: dict = {}                    # each marker name resolved once, the way the kernel does
    for raw in ii_text.split("\n"):
        m = _PP_LINEMARK.match(raw)
        if m is not None:
            line = int(m.group(1))     # the next line is line N
            # a #line can name any path: one the read jail hides is no file, as a missing one is
            # not, and is never looked at (toolbox.visible_path)
            cur_is_target = visible_path(m.group(2), seen) == target
            continue
        if cur_is_target and raw.strip():
            active.add(line)
        line += 1
    return active


def _branch_analysis(stripped: str) -> List[dict]:
    """``{start, end, direct}`` per conditional branch: the 1-based body span
    and the lines it owns directly, not through a nested conditional. Positions
    only; an unbalanced ``#endif``/``#else`` is ignored. ``direct`` keeps a live
    outer branch of only #defines from dimming because of a nested dead one."""
    lines = stripped.split("\n")
    n = len(lines)
    branches: List[dict] = []
    stack: List[int] = []                   # open branch indices
    i = 0
    while i < n:
        first = i + 1
        m = _PP_DIRECTIVE.match(lines[i])
        last = i                            # 0-based
        while last < n - 1 and lines[last].endswith("\\"):
            last += 1
        last1 = last + 1
        if m is not None:
            kw = m.group(1)
            if kw in ("if", "ifdef", "ifndef"):
                branches.append({"start": last1 + 1, "end": None, "direct": set()})
                stack.append(len(branches) - 1)
            elif kw in ("elif", "else"):
                if stack:
                    branches[stack.pop()]["end"] = first - 1
                branches.append({"start": last1 + 1, "end": None, "direct": set()})
                stack.append(len(branches) - 1)
            elif kw == "endif":
                if stack:
                    branches[stack.pop()]["end"] = first - 1
        elif stack:
            # any other logical line belongs to the innermost open branch
            inner = stack[-1]
            for ln in range(first, last1 + 1):
                branches[inner]["direct"].add(ln)
        i = last + 1
    return [b for b in branches
            if b["end"] is not None and b["start"] <= b["end"]]


def _conditional_branches(stripped: str) -> List[Tuple[int, int]]:
    """1-based inclusive body span of each conditional branch."""
    return [(b["start"], b["end"]) for b in _branch_analysis(stripped)]


def _excluded_regions(src_text: str, ii_text: str, src_path: str
                      ) -> List[List[int]]:
    """Branch bodies this define set made dead, as sorted 1-based ``[start,
    end]`` ranges: cpp kept none of their lines and a directly owned line would
    emit code. Empty when the source remaps its lines with ``#line``."""
    stripped = _strip_comments(src_text)
    if _source_remaps_lines(stripped):
        return []
    kinds = _line_kinds(stripped)
    active = _active_source_lines(ii_text, src_path)
    out: List[List[int]] = []
    for b in _branch_analysis(stripped):
        start, end = b["start"], b["end"]
        if any(ln in active for ln in range(start, end + 1)):
            continue
        if any(kinds.get(ln) == "emit" for ln in b["direct"]):
            out.append([start, end])
    out.sort()
    return out


def _load_build(cfg: _OpConfig, name: str
                ) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """The stored launch-spec build record (recompile's layer), or a refusal for
    a corrupt store. Its ``resolved_nvcc_flags`` omit the defines' ``-D``, which
    live in ``build.defines``."""
    try:
        return _ls.build_view(_ls.load_store(cfg.workdir, name)), None
    except ValueError as e:
        return None, (500, {
            "ok": False, "stage": "launch-spec-store",
            "error": f"{e} — delete the file, POST /api/launch_spec "
                     "{'clear': true}, or send 'defines' explicitly to bypass it"})


def _resolve_defines(cfg: _OpConfig, name: str, build: Optional[dict], body: dict):
    """``(BuildDefines or None, refusal)``: the define set as recompile resolves it
    (serve/plan_build_defines.resolve_defines), from the stored build record and the kernels' plans."""
    resolved, _unread, refusal = plan_build_defines.resolve_defines(
        cfg, name, body.get("defines"), _ls.resolved_defines(build))
    return resolved, refusal


def _artifact_arch(cfg: _OpConfig, name: str) -> Optional[str]:
    """The artifact's arch, else the serve's default
    (``#if __CUDA_ARCH__`` branches depend on it)."""
    arch = getattr(cfg, "arch", None)
    try:
        art = versions.read_artifact(cfg.data_dir, name)
        if isinstance(art.get("arch"), str):
            arch = art["arch"]
    except (OSError, ValueError):
        pass
    return arch


def _quote_context(cfg: _OpConfig, path: str) -> requote.QuoteContext:
    """The main file the view compiled, ``path``, as it is on disk, so a message's line is the line
    it names. A tree's other files get no line, since no record says what a failed build left in
    them, and the artifact's text is an older build's."""
    try:
        # a whole posted body is at most _MAX_BODY (validate.py), so a source the view quotes is too
        text = nofollow.read_regular(path, max_bytes=_MAX_BODY).decode("utf-8", "replace")
    except OSError:
        text = None
    return requote.for_reader(cfg, {os.path.basename(path): text}, (os.path.dirname(path),))


def _hidden_text(cfg: _OpConfig):
    """``marker path -> the line that stands for its text`` for a header under a root this reader
    may not see (library_sources.hidden_from, as for library_source), else None; None for a reader
    who sees every root. Only what the markers give to such a header goes: a macro of it expanded
    in the person's own lines stays."""
    hidden = library_sources.hidden_from(cfg.data_dir, getattr(cfg, "private_workspace", False))
    if not hidden:
        return None
    label = library_sources.labeller()

    def note(path: str):
        hit = label(path)
        return (f"// {hit[1]}: {library_sources.owner_only_reason(hit[0])}"
                if hit is not None and hit[0] in hidden else None)
    return note


def _op_source_preprocessed(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The artifact's current source after the C preprocessor ran with its
    resolved define set — which ``#if`` branches survived, how macros expanded.
    Read-only (``defines`` overrides the stored set, like recompile; no hash
    moves).  The reply carries the resolved ``defines``/``defines_from`` so it
    is self-describing; the ``source`` text rides ``max_bytes`` like any large
    read."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    kerr = unknown_keys(body, SOURCE_PREPROCESSED_KEYS, "source_preprocessed")
    if kerr is not None:
        return kerr

    path = _find_source(cfg, name)
    if path is None:
        known = _artifact_known(cfg, name)
        return refuse(404, "request", "no_source",
                      f"artifact {name!r} has no source on this serve"
                      + ("" if known else " (no such artifact)")
                      + ": build one with recompile / kernel_new {name, source}")

    build, berr = _load_build(cfg, name)
    if berr is not None:
        return berr
    resolved, derr = _resolve_defines(cfg, name, build, body)
    if derr is not None:
        return derr
    define_tokens, defines_from = resolved.tokens, resolved.defines_from

    # Base flags come from the build record without the defines' -D, so
    # defines: {} really clears a branch. Running nvcc is a compile, so the flags
    # face this serve's nvcc policy: a `safe` serve refuses a -ccbin an
    # `arbitrary` build left behind.
    base_flags = _ls.resolved_nvcc_flags(build)
    if base_flags is None:
        base_flags = list(_ls.DEFAULT_NVCC_FLAGS)
    base_flags, flag_err = validate_flags(
        base_flags, policy=getattr(cfg, "nvcc_flags_policy", None),
        label="the artifact's stored nvcc_flags")
    if flag_err is not None:
        return refuse(400, "nvcc-policy", "flags_refused",
                      "this serve's NVCC policy refuses the artifact's stored "
                      "build flags for a preview: " + flag_err)
    arch = _artifact_arch(cfg, name)

    if not nvtools.have_toolchain():
        return refuse(400, "toolchain", "no_toolchain",
                      "the preprocessed view needs the host CUDA toolchain "
                      "(nvcc); none is available on this serve")

    # The build's include path: the source preprocesses where it lies, a tree's with its
    # recorded -I dirs (a one-file build's with its own directory). A header none of them
    # finds refuses with preprocess_failed naming it.
    from ..trace_scan import preprocessed_device_source
    from .buildmemo import source_build
    # under the kernel's own directory, not a work-dir sibling, so the per-op tool sandbox (which lets
    # a tool read and write only this kernel's directory) can open the preprocessor's output; in its
    # product cache, because a read's scratch is not the kernel's state (a delete confirmed meanwhile
    # in another tab would see the kernel changed)
    from .. import product_cache
    sp_base = product_cache.owner_directory(cfg.workdir, name) or os.path.join(cfg.workdir, name)
    os.makedirs(sp_base, exist_ok=True)
    # a scratch_dir, so the serve's kill of this worker mid-compile removes it too
    with nvtools.scratch_dir("sp-", sp_base) as tmp:
        out = os.path.join(tmp, os.path.splitext(os.path.basename(path))[0] + ".cubin")
        # raw_sink keeps full-path linemarkers for dimming; ``text`` is redacted
        raw_sink: List[str] = []
        text, refusal = preprocessed_device_source(
            path, out=out, arch=arch or "sm_89", nvcc_flags=base_flags,
            define_tokens=define_tokens,
            include_dirs=source_build(cfg.workdir, cfg.data_dir, name, path)[1],
            raw_sink=raw_sink, quote=lambda text: requote.requote(text, _quote_context(cfg, path)),
            hide=_hidden_text(cfg))

    if refusal is not None:
        return refuse(400, "preprocess", refusal.get("code", "preprocess_failed"),
                      refusal.get("reason") or refusal.get("error", "preprocess failed"))

    # Dead branches come from the full .ii before the binding pages ``source``,
    # so the browser never pulls the .ii. An unreadable source means no dimming.
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            src_text = f.read()
        # prefer the raw .ii (full-path markers) over the redacted text
        ii_for_regions = raw_sink[0] if raw_sink else text
        excluded = _excluded_regions(src_text, ii_for_regions, path)
    except OSError:
        excluded = []

    return 200, {"ok": True, "name": name, "arch": arch,
                 "source": text,
                 "excluded_lines": excluded,
                 "defines": sorted(define_tokens or []),
                 "defines_from": defines_from,
                 "ms": _ms(t0)}

"""``POST /api/defines_list {name}``: the artifact's resolved define set, read-only.

Each define reports ``name``/``value`` (``null`` for a bare define), ``source``
(``request`` > ``launch_spec`` > ``plan`` > ``infile`` > ``default``: the layer that gave the name, where
a plan's defines sit under the request's or the record's set and an in-file ``#plan`` block's under its
kernel's plan, docs/PLAN_DEFINES.md),
``uses`` (a per-line word-boundary scan of the comment-stripped source: string
literals still count, comments do not), and ``makes_active``/``makes_excluded``.

That split is derived, not a reimplemented preprocessor: the raw ``#if``
structure says which branches a define governs, and the preprocessed view
(preprocess_ops, reused verbatim with its nvcc policy and refusals) says which
source lines survived with content. A branch with a live line is active, one
without is excluded, and one with no code is in neither list. The preprocess runs
only when a resolved define appears in a directive.

Out of scope: conditions longer than a backslash-joined run, directives emitted
by macros, and ``#if`` text inside a string at column 0. Sources match by
basename, which the preprocess's single include path makes unambiguous.
"""
from __future__ import annotations

import os
import re
import time
from typing import List, Optional, Set, Tuple

from .. import nvtools
from ..plan_infile import strip_comments
from .preprocess_ops import (_artifact_arch, _line_kinds, _load_build, _resolve_defines,
                             _op_source_preprocessed)
from .patches import _artifact_known, _find_source
from .validate import _OpConfig, _ms, _req_name, refuse, unknown_keys

# ``defines`` overrides the stored set like recompile's, describing a
# hypothetical set without changing the artifact
DEFINES_LIST_KEYS = frozenset({"name", "defines"})

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
# longest keywords first so ``#ifdef`` never reads as ``#if`` + ``def``
_DIRECTIVE_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|elif|else|endif|if)\b(.*)$")
_MARKER_RE = re.compile(r'^#\s+(\d+)\s+"([^"]*)"')


def _split_token(tok: str) -> Tuple[str, Optional[str]]:
    """``"REAL=double"`` -> ``("REAL", "double")``, ``"DEBUG"`` -> ``("DEBUG", None)``."""
    if "=" in tok:
        name, value = tok.split("=", 1)
        return name, value
    return tok, None


def _cond_names(expr: str) -> Set[str]:
    """Identifiers in a comment-stripped condition, except ``defined``."""
    return {i for i in _IDENT_RE.findall(expr) if i != "defined"}


def _scan_conditionals(lines: List[str]) -> List[dict]:
    """Branches of the comment-stripped source's ``#if`` structure:
    ``{open_line, directive, body_start, body_end, direct, group_names}``. A
    continued condition is joined so every identifier counts. ``direct`` holds
    the body lines the branch owns itself, not through a nested group.
    ``group_names`` holds every define named in the if-group's conditions:
    flipping any of them can change any branch, so it is the attribution key."""
    out: List[dict] = []
    stack: List[dict] = []   # {"names", "branches", "cur"} per open group
    n = len(lines)
    i = 0
    while i < n:
        m = _DIRECTIVE_RE.match(lines[i])
        if m is None:
            if stack:
                stack[-1]["cur"]["direct"].add(i + 1)
            i += 1
            continue
        kw, rest = m.group(1), m.group(2)
        open_line = i + 1
        # only condition-bearing directives continue; #else/#endif never swallow a line
        j = i
        cond = rest
        if kw in ("if", "ifdef", "ifndef", "elif"):
            while lines[j].rstrip().endswith("\\") and j + 1 < n:
                j += 1
                cond += "\n" + lines[j]
        body_start = j + 2
        directive = lines[i].strip()
        if kw in ("if", "ifdef", "ifndef"):
            branch = {"open_line": open_line, "directive": directive,
                      "body_start": body_start, "direct": set()}
            stack.append({"names": set(_cond_names(cond)),
                          "branches": [branch], "cur": branch})
        elif kw in ("elif", "else"):
            if stack:                        # a stray #elif/#else is ignored
                g = stack[-1]
                g["cur"]["body_end"] = open_line - 1
                if kw == "elif":
                    g["names"] |= _cond_names(cond)
                branch = {"open_line": open_line, "directive": directive,
                          "body_start": body_start, "direct": set()}
                g["branches"].append(branch)
                g["cur"] = branch
        else:
            if stack:
                g = stack.pop()
                g["cur"]["body_end"] = open_line - 1
                names = frozenset(g["names"])
                for b in g["branches"]:
                    b["group_names"] = names
                    out.append(b)
        i = j + 1
    # a missing #endif closes the open groups at EOF, so no branch is dropped
    while stack:
        g = stack.pop()
        g["cur"].setdefault("body_end", n)
        names = frozenset(g["names"])
        for b in g["branches"]:
            b["group_names"] = names
            out.append(b)
    return out


def _content_lines(preprocessed: str, src_basename: str) -> Set[int]:
    """Source lines that survived the preprocess with content, by cpp line-marker
    tracking: dropped lines come out blank or are jumped by a marker, so a line
    is live exactly when it has text under our file. Pure; matched by basename."""
    live: Set[int] = set()
    cur_file: Optional[str] = None
    cur_line = 0
    for phys in preprocessed.split("\n"):
        m = _MARKER_RE.match(phys)
        if m is not None:
            cur_line = int(m.group(1))
            cur_file = os.path.basename(m.group(2))
            continue
        if cur_file == src_basename:
            if phys.strip():
                live.add(cur_line)
            cur_line += 1
    return live


def _uses_of(name: str, scan_lines: List[str], raw_lines: List[str]) -> List[dict]:
    """``[{line, text}]`` for word-boundary matches of ``name`` in
    ``scan_lines`` (comments stripped), reporting the raw line."""
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    out: List[dict] = []
    for i, code in enumerate(scan_lines):
        if pat.search(code):
            out.append({"line": i + 1, "text": raw_lines[i].rstrip()})
    return out


def _region(branch: dict) -> dict:
    """An ``#if`` region: its directive's line and text and the body's ``[start, end]``."""
    return {"line": branch["open_line"], "directive": branch["directive"],
            "body_lines": [branch["body_start"], branch["body_end"]]}


def _regions_for(name: str, branches: List[dict], live: Set[int],
                 code_lines: List[str]) -> Tuple[List[dict], List[dict]]:
    """``(makes_active, makes_excluded)`` for the groups ``name`` governs, by
    source_preprocessed's rule (``_excluded_regions``): a branch with a line cpp
    kept is active; one with none is excluded only when a line it owns directly
    would emit code (``_line_kinds`` "emit"). cpp blanks comments and directives
    in kept and dropped branches alike, so a branch of only those (a
    ``#define``-only one, or one whose code sits in a nested group) is in
    neither list. ``code_lines``: the comment-stripped source."""
    kinds = _line_kinds("\n".join(code_lines))
    active: List[dict] = []
    excluded: List[dict] = []
    for b in branches:
        if name not in b.get("group_names", ()):
            continue
        if any(ln in live for ln in range(b["body_start"], b["body_end"] + 1)):
            active.append(_region(b))
        elif any(kinds.get(ln) == "emit" for ln in b.get("direct", ())):
            excluded.append(_region(b))
    return active, excluded


def _op_defines_list(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The artifact's resolved preprocessor define set, each define with its
    source uses and the ``#if`` regions it makes active/excluded.  Read-only
    (``defines`` overrides the stored set, like recompile; no hash moves)."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    kerr = unknown_keys(body, DEFINES_LIST_KEYS, "defines_list")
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
    chosen, derr = _resolve_defines(cfg, name, build, body)
    if derr is not None:
        return derr
    tokens, defines_from = chosen.tokens, chosen.defines_from

    try:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8", "replace")
    except OSError as e:
        return refuse(400, "source", "source_unreadable",
                      f"could not read the artifact's source: {e}")
    raw_lines = text.split("\n")
    scan_lines = strip_comments(text).split("\n")

    arch = _artifact_arch(cfg, name)
    branches = _scan_conditionals(scan_lines)
    # a preprocess is worth running only when a define appears in a directive
    governed: Set[str] = set().union(*(b["group_names"] for b in branches)) \
        if branches else set()
    resolved = [_split_token(t) for t in (tokens or [])]
    needs_view = any(nm in governed for nm, _ in resolved)

    live: Set[int] = set()
    if needs_view:
        # forward the request's own ``defines`` so the view resolves the same tokens
        if not nvtools.have_toolchain():
            return refuse(400, "toolchain", "no_toolchain",
                          "classifying the #if regions needs the host CUDA "
                          "toolchain (nvcc) to run the preprocessor; none is "
                          "available on this serve")
        sub = {"name": name}
        if body.get("defines") is not None:
            sub["defines"] = body["defines"]
        code, rep = _op_source_preprocessed(cfg, sub)
        if not (code == 200 and rep.get("ok")):
            return code, rep
        live = _content_lines(rep.get("source") or "", os.path.basename(path))

    defines: List[dict] = []
    for nm, value in resolved:
        uses = _uses_of(nm, scan_lines, raw_lines)
        active, excluded = ([], [])
        if needs_view and nm in governed:
            active, excluded = _regions_for(nm, branches, live, scan_lines)
        defines.append({"name": nm, "value": value, "source": chosen.sources.get(nm, defines_from),
                        "uses": uses, "makes_active": active,
                        "makes_excluded": excluded})

    return 200, {"ok": True, "name": name, "arch": arch,
                 "defines": defines, "defines_from": defines_from,
                 "ms": _ms(t0)}

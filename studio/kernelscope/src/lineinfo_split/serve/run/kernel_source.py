"""What a kernel's source and symbols say: its declaration region, extern shared,
2-D tiles, and the spellings that name one kernel."""
from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
import zlib
from typing import List, Optional, Tuple

from rsi_core import forksafe

from ... import libraries, request_memo
from ..validate import _OpConfig
from .base import codeless_refusal


# Two specifiers of one declaration, in either order: nvcc 13.4 compiles a line
# break, `volatile`, `__align__(16)` or an attribute between them to a dynamic array.
_EXTERN_SHARED = re.compile(r"\bextern\b[^;{}]*?\b__shared__\b"
                            r"|\b__shared__\b[^;{}]*?\bextern\b")
# A directive, continuations included, read on its own as after preprocessing.
# A conditional ends a declaration: `extern` under `#if 0` and `__shared__` under
# `#else` are two.
_DIRECTIVE = re.compile(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", re.M)
_CONDITIONAL = re.compile(r"[ \t]*#[ \t]*(?:if|ifdef|ifndef|elif|elifdef"
                          r"|elifndef|else|endif)\b")
# Comments, literals and numbers in one left-to-right pass: `//` inside a string
# is text, and a number is one token so a digit separator (1'000) never opens a
# character literal. A character literal may be empty (''), as gcc lexes one. An
# opener with no end, tried after the closed forms, is one token to where gcc
# stops reading it (a comment or raw string to the end of the text, a quote to
# the end of its line), so the pass stays linear; trying every opener inside it
# again took time in the square of the text's length. The include guard reads
# them the same way (lineinfo_split/include_guard.py).
_COMMENT_OR_LITERAL = re.compile(
    r'(?<![A-Za-z0-9_])(?:u8|[uUL])?R"(?P<d>[^()\\\s]{0,16})\(.*?\)(?P=d)"'
    r"|(?<![A-Za-z0-9_.])\.?[0-9](?:[eEpP][+-]|[0-9A-Za-z_.]|'(?=[0-9A-Za-z]))*"
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?:u8|[uUL])?'(?:\\.|[^'\\\n])*'"
    r'|/\*.*?\*/|//[^\n]*'
    r'|/\*.*|(?<![A-Za-z0-9_])(?:u8|[uUL])?R"[^()\\\s]{0,16}\(.*'
    r"""|"(?:\\.|[^"\\\n])*|(?:u8|[uUL])?'(?:\\.|[^'\\\n])*""", re.S)


def _blank_comments_and_literals(src: str) -> str:
    def blank(m):
        tok = m.group()
        if tok.startswith("/"):
            return " "
        return tok if tok[0].isdigit() or tok[0] == "." else '""'
    return _COMMENT_OR_LITERAL.sub(blank, src)


_COND_DIRECTIVE = re.compile(r"[ \t]*#[ \t]*(if|ifdef|ifndef|elif|elifdef"
                             r"|elifndef|else|endif)\b(.*)", re.S)
_LITERAL_TRUTH = re.compile(r"\(?\s*([01])\s*\)?\s*\Z")


def _blank_inactive_branches(src: str):
    """Blank every branch a literal `#if 0` / `#if 1` switches off -> (text, spans).

    Other conditions name macros this reader does not evaluate, so their branches stay; `spans` are
    those groups whose branches leave the braces uneven. Length and newlines are kept."""
    out, pos, stack, spans = [], 0, [], []

    def blank(text):
        return re.sub(r"[^\n]", " ", text)

    def live():
        return all(g["state"] in ("on", "unknown") for g in stack)

    def keep(text):
        if not live():
            out.append(blank(text))
            return
        n = text.count("{") - text.count("}")
        for g in stack:
            g["bal"] += n
        out.append(text)

    def end_branch(g):
        if g["state"] in ("on", "unknown") and g["bal"]:
            g["uneven"] = True
        g["bal"] = 0

    for m in _DIRECTIVE.finditer(src):
        keep(src[pos:m.start()])
        pos = m.end()
        d = _COND_DIRECTIVE.match(m.group())
        if d is None:
            out.append(m.group() if live() else blank(m.group()))
            continue
        kw, cond = d.group(1), d.group(2).strip()
        lit = (_LITERAL_TRUTH.match(cond) if kw in ("if", "elif") else None)
        if kw in ("if", "ifdef", "ifndef"):
            if not live():
                g = {"state": "dead"}
            else:
                state = ("unknown" if lit is None else "on" if lit.group(1) == "1" else "off")
                g = {"start": m.start(), "state": state, "bal": 0, "taken": state == "on",
                     "all_off": state == "off", "unknown": state == "unknown", "uneven": False}
            out.append(blank(m.group()) if g["state"] == "dead" else m.group())
            stack.append(g)
            continue
        if not stack:
            out.append(m.group() if live() else blank(m.group()))
            continue
        g = stack[-1]
        if g["state"] == "dead":
            out.append(blank(m.group()))
            if kw == "endif":
                stack.pop()
            continue
        end_branch(g)
        out.append(m.group())
        if kw == "endif":
            stack.pop()
            if g["unknown"] and g["uneven"]:
                spans.append((g["start"], m.end()))
            continue
        if g["taken"] or (lit is not None and lit.group(1) == "0"):
            state = "off"
        elif kw == "else" or lit is not None:
            state = "on" if g["all_off"] else "unknown"
        else:
            state = "unknown"
        g["state"] = state
        g["taken"] = g["taken"] or state == "on"
        g["all_off"] = g["all_off"] and state == "off"
        g["unknown"] = g["unknown"] or state == "unknown"
    keep(src[pos:])
    for g in stack:
        if g["state"] != "dead":
            end_branch(g)
            if g["unknown"] and g["uneven"]:
                spans.append((g["start"], len(src)))
    return "".join(out), spans


def kernel_region(src_path: str, kernel: str) -> str:
    """The text of `kernel` from its `__global__` to its closing brace; "" means "cannot tell".

    The window is narrow so a sibling or a later `__device__` helper is not
    attributed to the kernel. Overloads are all returned, joined: reading only
    the first would launch an `extern __shared__` overload with zero bytes."""
    src = read_source_text(src_path)
    return "" if src is None else kernel_region_text(src, kernel)


def build_unit(cfg, name: str, src_path: str, arch: Optional[str] = None,
               look=None) -> tuple:
    """``(main, arch, defines, -I dirs, nvcc flags)``: what preprocesses ``name``'s source at
    ``src_path`` as its build did (its recorded defines, include dirs and flags under this serve's
    policy; None flags when it refuses them or the define check refuses a recorded define) for
    ``arch``, the arch the launch runs (default: the
    artifact's). ``look``: a saved state (serve/look_measure.py), whose frozen artifact and build
    block say how its frozen source at ``src_path`` was built."""
    from ...clang_setup import defines_to_flags
    from ..buildmemo import defines_of, recorded_build, source_build
    from ..nvcc_policy import validate_flags
    if look is not None:
        facts = look.art
        build = (look.desc or {}).get("build") or {}
    else:
        try:
            facts = _artifact_facts(cfg.data_dir, name, cfg.workdir)
        except (OSError, ValueError):
            facts = {}
        build = recorded_build(cfg.data_dir, name)
    _root, incs, defines = source_build(cfg.workdir, cfg.data_dir, name, src_path, build=build)
    flags, why = validate_flags(defines_of(build, facts.get("nvcc_flags"))[0] or [],
                                policy=getattr(cfg, "nvcc_flags_policy", None),
                                label="the artifact's nvcc_flags")
    try:
        defines_to_flags(defines)         # nvcc runs a define's value through a shell
    except ValueError as e:
        why = why or str(e)
    return (src_path, arch or facts.get("arch") or cfg.arch, tuple(defines), tuple(incs),
            None if why is not None else tuple(flags))


# A unit's preprocessed project text, kept per main and settings while what its run read holds:
# the toolchain that ran (nvcc, the environment it runs under and the host compiler, by their
# files), every file it read by its signature under the spelling it was read by (a link retargeted
# is another file), and every place an include or a __has_include could find another file first
# or newly (:func:`_unit_probes`). A guard asked again (each kernel, the preview, the hint) runs
# no nvcc. A run that cannot say what it read keeps nothing.
_UNIT_TEXT: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_UNIT_TEXT_LOCK = forksafe.fresh(threading.Lock())
_UNIT_TEXT_MAX = 16
_LINEMARK = re.compile(r'#\s*(?:line\s+)?\d+\s+"((?:[^"\\]|\\.)*)"')
# what a file's #include and __has_include lines name, literally or not (a macro: computed)
_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include(?:_next)?[ \t]*([<"])([^>"\n]+)[>"]', re.M)
_ANY_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include(?:_next)?(?![A-Za-z0-9_])', re.M)
_COMMENT = re.compile(rb'/\*.*?\*/|//[^\n]*', re.S)
#: past this many names an include could look for in one project directory, the directory is held
#: by its stat rather than name by name
_PROJECT_NAMES_MAX = 16
_HAS_INCLUDE = re.compile(rb'__has_include(?:_next)?[ \t]*\([ \t]*([<"])([^>"\n]+)[>"][ \t]*\)')
_ANY_HAS_INCLUDE = re.compile(rb'__has_include(?:_next)?[ \t]*\(')


def _file_sig(path: str):
    # with the ctime: tar, cp -p and utime restore an mtime, never a ctime
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


_UNSEEN = object()
#: one request (an op): a unit's text that a check or a run vouched for in it is answered again
#: from the request's memo, keyed by the unit as asked, so the toolchain, the system headers and
#: every other file the run read are checked once per request, not once per hit (a launch preview
#: reads one unit per kernel)
request_scope = request_memo.scope


def unit_text(unit: tuple) -> Optional[str]:
    """The project's part of ``unit``'s device-side translation unit as its build preprocesses it
    (system and toolkit headers left out, CUDA's attributes spelled back), or None when it does not
    preprocess."""
    seen = request_memo.memo("unit_text")
    if seen is not None:
        try:
            got = seen.get(unit, _UNSEEN)
        except TypeError:                # a unit that does not hash is checked every time
            got = _UNSEEN
        if got is not _UNSEEN:
            return got
    return _unit_text_checked(unit)


def _unit_text_checked(unit: tuple) -> Optional[str]:
    key = (os.path.realpath(unit[0]),) + tuple(unit[1:])
    with _UNIT_TEXT_LOCK:
        hit = _UNIT_TEXT.get(key)
    held = None if hit is None else _unit_watch(key, hit[3])
    token = None
    if held is not None:
        quiet, token = _watch_quiet(held)
        if quiet and _fresh_hit(hit) and _unit_project_holds(hit[3], held.places):
            # the toolchain, the system headers and the system places stood still since a full
            # check passed (rsi_core.fswatch); the project's files and places are statted as ever
            _vouched(unit, hit[1])
            return hit[1]
    # the full check, which is the watch's baseline when _watch_quiet armed it just now. The
    # toolchain is checked under one snapshot of the environment, which is the one vouched for
    env = _env_state()
    tools = _unit_tools(key, env)
    # the toolchain first: another nvcc, environment or host compiler preprocesses other text
    if hit is not None and tools is not None and hit[3][0] == tools and _fresh_hit(hit) \
            and _unit_stamp_holds(*hit[3][1:]):
        if token is not None:
            _watch_passed(held, token, env)
        _vouched(unit, hit[1])
        return hit[1]
    dkey = _unit_disk_key(key, tools)
    if dkey is not None:
        kept = _kept_unit_text(dkey)
        if kept is not None:
            deps, text, written, stamp = kept
            _keep_unit_text(key, deps, text, written, (tools,) + stamp)
            _vouched(unit, text)
            return text
    from ...entries import _CLOSURE_SETTLE_NS
    system: list = []
    search: dict = {}
    started = time.time_ns() - _CLOSURE_SETTLE_NS
    deps, text = _preprocess(*unit, system_out=system, search_out=search)
    # kept only when the toolchain is named, every file the run read is known and none was
    # written during it, and every place it could have probed is known and stood still since
    # before it began
    if deps is None or tools is None or not search.get("dirs") \
            or any(sig is None for _raw, _f, sig in system) or _unit_tools(key) != tools:
        return text
    probes, computed = _unit_probes(search, started)
    if probes is None or not _links_settled(
            [p for p, _sig in probes] + [raw for raw, _f, _sig in system] + list(deps), started):
        return text
    from ... import disk_memo
    # a computed #include is held by the names the run found (_resolved_names), never a tree
    trees = None
    stamp = (deps, system, probes, trees)
    _keep_unit_text(key, deps, text, None, (tools,) + stamp)
    _vouched(unit, text)
    if dkey is not None and _unit_disk_key(key, tools) == dkey:
        disk_memo.put("unit_text", dkey, [[[f, sig] for f, sig in deps.items()], text,
                                          system, probes, trees])
    return text


class _Held:
    """What the file watch (rsi_core.fswatch) holds for one memo entry: its stamp, the process
    that saw it (a watch is armed only by a process checking the entry a second time, so a forked
    child that serves one op pays for no arming), the watch, the system places it covers, and the
    arming a full check passed under, with the environment then."""

    __slots__ = ("stamp", "pid", "lock", "watch", "places", "passed", "env", "plans")

    def __init__(self, stamp: tuple) -> None:
        self.stamp, self.pid, self.lock = stamp, os.getpid(), threading.Lock()
        self.watch = self.passed = self.env = None
        self.places: frozenset = frozenset()
        self.plans = 0


# a forked child takes none of the parent's watches, and arms its own on its second check of an
# entry (_unit_watch)
_UNIT_WATCH: "dict[tuple, _Held]" = forksafe.fresh({})
_UNIT_WATCH_LOCK = forksafe.fresh(threading.Lock())


def _env_state() -> tuple:
    """What the toolchain check reads beside files: CUDA_BIN and a snapshot of the process
    environment (the allowlist nvcc runs under and the PATH gcc is found on are picked from it),
    as the encoded mapping os.environ keeps, which copies in about a microsecond."""
    from ... import nvtools
    return nvtools.CUDA_BIN, dict(getattr(os.environ, "_data", None) or os.environ)


def _close_held(held: Optional[_Held]) -> None:
    """Give back the watch descriptors a dropped entry's watch holds."""
    if held is not None and held.watch is not None and held.pid == os.getpid():
        with held.lock:
            held.watch.close()


def _watch_quiet(held: _Held) -> tuple:
    """``(whether the toolchain and the system files stand as a full check found them, the
    arming the caller's full check is the baseline of)``. A watch that heard a change, or was
    never armed, is armed again here, before that check."""
    env = _env_state()
    with held.lock:
        w = held.watch
        if w is None:
            return False, None
        quiet = w.quiet()
        token = w.token
        if quiet and token is not None and token is held.passed and env == held.env:
            return True, None
        return False, token


def _watch_passed(held: _Held, token, env: tuple) -> None:
    """A full check that began after ``token``'s arming passed: a quiet watch on that arming
    vouches for it. Another thread that armed it again since leaves it to its own check."""
    with held.lock:
        if held.watch is not None and held.watch.token is token:
            held.passed, held.env = token, env


def _unit_watch(key: tuple, stamp: tuple) -> Optional[_Held]:
    """The watch over what ``stamp`` holds outside the project (:func:`_watch_plan`), made when
    this process checks the entry a second time; None before that, and when nothing can be
    watched (a plan that cannot be armed is made once more, then the entry is checked by stats)."""
    from rsi_core import fswatch
    with _UNIT_WATCH_LOCK:
        held = _UNIT_WATCH.get(key)
        first = held is None or held.stamp is not stamp or held.pid != os.getpid()
        if first:
            _UNIT_WATCH[key] = _Held(stamp)     # (another entry's, or one dropped from here)
        elif held.watch is not None and not held.watch.failed:
            return held
        else:
            if held.watch is not None and held.watch.why == "full":
                held.plans = 2          # another plan would meet the same cap: stats it is
            if held.plans >= 2:
                return None
            held.plans += 1
    if first:
        _close_held(held)
        return None
    plan = _watch_plan(stamp)
    with held.lock:
        if held.watch is not None:
            held.watch.close()          # it failed, so it holds nothing; closed all the same
        if plan is None:
            held.watch, held.plans = None, 2
            return None
        lookups, listings, places = plan
        held.watch = fswatch.Watch(lookups=lookups, listings=listings)
        held.places, held.passed = places, None
    return held


#: past this many lookups a unit is checked by stats alone
_WATCH_MAX = 8192


def _watch_plan(stamp: tuple) -> Optional[tuple]:
    """``(lookups, listings, system places)`` a watch must cover so that a quiet one vouches for
    everything ``stamp`` holds outside the project: the lookup of each system header, of nvcc
    and the nvcc.profile beside its path and beside its real file, and of gcc in each PATH
    directory; and the listing of each place held under a system root. fswatch watches every
    directory each one passes, links followed, and the file it ends at. nvcc and PATH are the
    ones the stamp's toolchain names, which a passing full check found again, so a PATH changed
    while this plans cannot point the watch elsewhere. None when there is nothing to watch, too
    much, or a path relative to the working directory, which nothing watches."""
    from ...parse_inputs import SKIP_PREFIXES
    from ...trace_scan import _toolkit_roots
    tools, _deps, system, probes, _trees = stamp
    if not system:
        return None
    try:
        nvcc, path = tools[0][0], dict(tools[1]).get("PATH")
    except (TypeError, IndexError, ValueError):
        return None
    if not isinstance(nvcc, str) or not isinstance(path, str):
        return None
    dirs = path.split(os.pathsep)
    lookups: list = [raw for raw, _real, _sig in system]
    lookups += [(nvcc, ("nvcc.profile",)), os.path.join(os.path.dirname(nvcc), "nvcc.profile")]
    lookups += [os.path.join(d, "gcc") for d in dirs]
    if not all(os.path.isabs(d) for d in dirs) \
            or not all(os.path.isabs(p if isinstance(p, str) else p[0]) for p in lookups):
        return None
    roots = tuple(os.path.realpath(r) + os.sep for r in _toolkit_roots()) + SKIP_PREFIXES
    listings = [p for p, sig in probes
                if sig is not None and os.path.isabs(p) and os.path.realpath(p).startswith(roots)]
    if len(lookups) + len(listings) > _WATCH_MAX:
        return None
    return tuple(lookups), tuple(listings), frozenset(listings)


def _unit_project_holds(stamp: tuple, system_places: frozenset) -> bool:
    """The part of a unit's stamp the watch does not cover: the project's files and places, and
    the trees an older entry may hold."""
    _tools, deps, _system, probes, trees = stamp
    if not all(_file_sig(f) == sig for f, sig in deps.items()):
        return False
    if not all(_file_sig(p) == sig for p, sig in probes if p not in system_places):
        return False
    if trees is not None:
        from ... import disk_memo
        return disk_memo.system_trees_hold(trees)
    return True


def _vouched(unit: tuple, text: Optional[str]) -> None:
    """Note ``unit``'s text as checked in the open request, if any (request_scope)."""
    seen = request_memo.memo("unit_text")
    if seen is not None:
        with contextlib.suppress(TypeError):
            seen[unit] = text


def _unit_stamp_holds(deps: dict, system: list, probes: list, trees) -> bool:
    """Whether a unit's run would read the same now: every project file has its signature, every
    system and toolkit header is the file it was under the spelling it was read by, every place it
    could have probed stands as it did, and the trees of files with a computed include too."""
    if not all(_file_sig(f) == sig for f, sig in deps.items()):
        return False
    if not all(_file_sig(p) == sig for p, sig in probes):
        return False
    if not all(_file_sig(raw) == sig for raw, _f, sig in system):
        return False
    if trees is not None:
        from ... import disk_memo
        return disk_memo.system_trees_hold(trees)
    return True


def _unit_probes(search: dict, settled_ns: int) -> tuple:
    """``([place, signature], files with a computed include)`` for a run's search, or
    ``(None, None)`` when a place moved at or after ``settled_ns`` or a file no longer reads.

    The places are where the preprocessor could look for each spelling an #include or a
    __has_include of a file it read names (inactive ones too): each search directory joined with
    the spelling's directory part, and for a quoted one the including file's directory too; for a
    ``-include`` the working directory first. Under a system or toolkit root a place is held by
    its directory's stat, which a name appearing, going or renamed over moves (by its nearest
    existing parent's when it does not exist), so a hit costs a stat per directory, not per name;
    elsewhere (the project, where the serve writes beside the sources) by the exact file each
    spelling would find there, present or not, so a cubin or a record written beside a source
    moves nothing. Every system search directory itself, and each it skipped as missing, is held
    too."""
    from ...parse_inputs import SKIP_PREFIXES
    from ...trace_scan import _toolkit_roots
    system = tuple(os.path.realpath(r) + os.sep for r in _toolkit_roots()) + SKIP_PREFIXES
    dirs = list(search.get("dirs") or ())
    cwd = search.get("cwd") or os.getcwd()
    whole: list = dirs + list(search.get("absent") or ())
    wanted: list = []
    computed: list = []

    def spell(base_dirs, spelled: str) -> None:
        sub, name = os.path.split(spelled)
        wanted.extend((os.path.join(d, sub), name) for d in base_dirs)
    for raw in search.get("read") or ():
        data = _read_bytes(raw)
        if data is None:
            return None, None
        includes, probes = _INCLUDE.findall(data), _HAS_INCLUDE.findall(data)
        # a directive whose name is a macro, comments aside (one in a comment names nothing)
        bare = _COMMENT.sub(b" ", data)
        if len(_INCLUDE.findall(bare)) != len(_ANY_INCLUDE.findall(bare)) \
                or len(_HAS_INCLUDE.findall(bare)) != len(_ANY_HAS_INCLUDE.findall(bare)):
            computed.append(raw)
        here = [os.path.dirname(raw) or "."]
        for quote, spelled in includes + probes:
            spelled = spelled.decode("utf-8", "replace")
            spell(here + dirs if quote == b'"' else dirs, spelled)
    if computed:
        _resolved_names(search.get("read") or (), dirs, computed, spell)
    for raw in search.get("command_line") or ():
        # a -include (nvcc's cuda_runtime.h): the working directory first, then the search
        base = next((d for d in sorted([cwd] + dirs, key=len, reverse=True)
                     if raw.startswith(d.rstrip(os.sep) + os.sep)), None)
        if base is not None:
            spell([cwd] + dirs, raw[len(base.rstrip(os.sep)) + 1:])
    held: dict = {}

    def hold_dir(place: str) -> bool:
        at = place
        while not os.path.isdir(at):
            up = os.path.dirname(at)
            if up == at:
                return False
            at = up
        if at not in held:
            sig = _file_sig(at)
            if sig is None or max(sig[2], sig[3]) >= settled_ns:
                return False
            held[at] = sig
        return True
    under_system: dict = {}

    def is_system(place: str) -> bool:
        if place not in under_system:
            under_system[place] = os.path.realpath(place).startswith(system)
        return under_system[place]
    # a system search directory created later joins the search; a project one's files are held
    # one by one below, which a new one's appearance moves too
    for place in whole:
        if is_system(place) and not hold_dir(place):
            return None, None
    names: dict = {}
    for place, name in dict.fromkeys(wanted):
        names.setdefault(place, []).append(name)
    for place, wanted_names in names.items():
        if is_system(place):
            if not hold_dir(place):
                return None, None
            continue
        if not os.path.isdir(place):
            # a project place that is not there: one stat says so until it is made
            if os.path.lexists(place):
                return None, None
            held.setdefault(place, None)
            continue
        if len(wanted_names) > _PROJECT_NAMES_MAX:
            # a project include directory every system header's <...> searches first: held by its
            # stat, as hundreds of absent names would cost a stat each
            if not hold_dir(place):
                return None, None
            continue
        for name in wanted_names:
            path = os.path.join(place, name)
            if path in held:
                continue
            sig = _file_sig(path)
            # one that came or changed just before or during the run may not be what it saw
            if sig is not None and max(sig[2], sig[3]) >= settled_ns:
                return None, None
            held[path] = sig
    return [[p, sig] for p, sig in held.items()], computed


def _links_settled(paths, settled_ns: int) -> bool:
    """Whether no symbolic link on the way to any of ``paths``, or on the way to a link's target,
    was made or retargeted at or after ``settled_ns``. The stamp's stats follow links, so a link
    switched between the run and the stamp would pair the run's text with the new places. Each
    path is walked as the kernel resolves it, a ``..`` after the link it follows, never folded
    away first (``jump/../h.h`` passes through ``jump``)."""
    seen: set = set()                    # prefixes already met as a directory or file, not a link
    try:
        cwd = os.getcwd()
    except OSError:
        return False
    for p in paths:
        if not _path_links_settled(os.path.join(cwd, p), settled_ns, seen):
            return False
    return True


def _path_links_settled(path: str, settled_ns: int, seen: set) -> bool:
    todo = [c for c in reversed(path.split(os.sep))]
    at, hops = os.sep, 0
    while todo:
        part = todo.pop()
        if part in ("", "."):
            continue
        if part == "..":
            at = os.path.dirname(at)
            continue
        nxt = os.path.join(at, part)
        if nxt in seen:
            at = nxt
            continue
        try:
            st = os.lstat(nxt)
        except OSError:
            return True                  # nothing is there: no link past it is read through
        if stat.S_ISLNK(st.st_mode):
            if max(st.st_mtime_ns, st.st_ctime_ns) >= settled_ns:
                return False
            hops += 1
            if hops > 64:
                return False             # a loop, or a chain too long to say
            try:
                target = os.readlink(nxt)
            except OSError:
                return False
            if target.startswith(os.sep):
                at = os.sep
            todo.extend(reversed(target.split(os.sep)))
            continue
        seen.add(nxt)
        at = nxt
    return True


def _resolved_names(read, dirs: list, computed: list, spell) -> None:
    """The places a computed #include could have found something else, from where the run found
    what it read. A macro-computed name gives no spelling to watch, but each file the run read was
    found in some search directory under some name: a file of that name in an earlier search
    directory, or in a computed includer's own directory (a quoted spelling searches it first),
    would win instead. So that name is held there, for every search directory the file lies
    under, which covers an #include_next too (it searches only later ones). A macro whose
    expansion changes is defined in a file the run read, which is held by content."""
    reals = [os.path.realpath(d) for d in dirs]
    here = list(dict.fromkeys(os.path.dirname(f) or "." for f in computed))
    parents: dict = {}
    for raw in read:
        parent = os.path.dirname(raw)
        rp = parents.get(parent)
        if rp is None:
            rp = parents[parent] = os.path.realpath(parent)
        real = os.path.join(rp, os.path.basename(raw))
        for i, d in enumerate(reals):
            if real.startswith(d.rstrip(os.sep) + os.sep):
                spell(dirs[:i] + here, real[len(d.rstrip(os.sep)) + 1:])


def _fresh_hit(hit: tuple) -> bool:
    # an answer read from the disk tier ages from when it was computed, here too
    from ... import disk_memo
    return disk_memo.fresh(hit[2])


def _keep_unit_text(key: tuple, deps: dict, text: Optional[str], written_ns: Optional[int],
                    stamp: tuple) -> None:
    with _UNIT_TEXT_LOCK:
        _UNIT_TEXT[key] = (deps, text, written_ns, stamp)
        _UNIT_TEXT.move_to_end(key)
        gone = []
        while len(_UNIT_TEXT) > _UNIT_TEXT_MAX:
            gone.append(_UNIT_TEXT.popitem(last=False)[0])
    with _UNIT_WATCH_LOCK:
        # seen by this process, which arms a watch on its next check (_unit_watch)
        dropped = [_UNIT_WATCH.get(key)]
        _UNIT_WATCH[key] = _Held(stamp)
        dropped += [_UNIT_WATCH.pop(k, None) for k in gone]
    for held in dropped:
        _close_held(held)


def _unit_tools(key: tuple, env: Optional[tuple] = None) -> Optional[tuple]:
    """The toolchain a unit's run uses: nvcc with the ``nvcc.profile`` it reads beside it (its
    include and define settings; ``nvcc -dryrun -E`` shows it reads nothing else but the host
    compiler) by content (identity.tool), the environment nvcc runs under (``NVCC_APPEND_FLAGS``,
    ``CPATH`` and the rest of the toolchain's allowlist) and the host compiler it runs, PATH's gcc
    by its file (an alternatives link switched moves it). None for another host compiler
    (``-ccbin``), which nothing names, or a tool that does not stat.

    ``env`` is an :func:`_env_state` snapshot, and every environment read here comes from it, so
    a caller that vouches for that snapshot vouches for what was checked even while another
    thread sets and restores a variable (variants.nvcc_append_flags does). None for a CUDA_BIN
    moved since the snapshot."""
    from rsi_core.proc import tool_env
    from ... import disk_memo, nvtools
    from ...trace_scan import _CCBIN_FLAGS
    cuda_bin, data = env if env is not None else _env_state()
    environ = {os.fsdecode(k): os.fsdecode(v) for k, v in data.items()}
    if (environ.get("NVCC_CCBIN") or "").strip() or any(
            isinstance(w, str) and w.split("=", 1)[0] in _CCBIN_FLAGS for w in key[4] or ()):
        return None
    tool = _nvcc_identity(nvtools.tool_path("nvcc"))
    tenv = tool_env(base=environ)
    host = disk_memo.tool_id(shutil.which("gcc", path=tenv.get("PATH", environ.get("PATH"))))
    if tool is None or host is None or nvtools.CUDA_BIN != cuda_bin:
        return None
    # and the shipped header libraries its preprocess searches (libraries.identity)
    return (tool, tuple(sorted(tenv.items())), host, tuple(map(tuple, libraries.identity())))


def _nvcc_identity(nvcc: str) -> Optional[tuple]:
    """``(nvcc's path, identity.tool of it and its nvcc.profile)``: nvcc reads the profile beside
    the path it was run by, and beside its real file when that is elsewhere. None when a file
    does not read."""
    from rsi_core import identity
    try:
        here = os.path.dirname(os.path.abspath(nvcc))
        there = os.path.dirname(os.path.realpath(nvcc))
        profiles = [p for p in dict.fromkeys(os.path.join(d, "nvcc.profile") for d in (here, there))
                    if os.path.lexists(p)]
        return (nvcc, tuple(profiles), identity.tool(nvcc, profiles))
    except OSError:
        return None


def _unit_disk_key(key: tuple, tools: Optional[tuple]) -> Optional[tuple]:
    """The disk name of a unit's text: the in-process memo's key with its toolchain
    (:func:`_unit_tools`), since a serve restarted with another runs another. None outside a disk
    scope (``disk_memo.scope``) or without a named toolchain."""
    from ... import disk_memo
    if disk_memo._SCOPE.get() is None or tools is None:
        return None
    return key + tools


def _kept_unit_text(dkey: tuple) -> Optional[tuple]:
    """``(deps, text, written, stamp)`` from the disk tier while what its run read holds
    (:func:`_unit_stamp_holds`), else None."""
    from ... import disk_memo
    kept, written_ns = disk_memo.get_dated("unit_text", dkey, disk_memo.MAX_AGE_S)
    try:
        deps = {f: disk_memo.tupled(sig) for f, sig in kept[0]}
        text = kept[1]
        system = [(str(raw), str(f), disk_memo.tupled(sig)) for raw, f, sig in kept[2]]
        probes = [[str(p), disk_memo.tupled(sig)] for p, sig in kept[3]]
        trees = kept[4]
        if not (isinstance(text, str) and all(isinstance(f, str) for f in deps)):
            return None
    except (TypeError, ValueError, IndexError):
        return None
    stamp = (deps, system, probes, trees)
    return (deps, text, written_ns, stamp) if _unit_stamp_holds(*stamp) else None


def _preprocess(main: str, arch: str, defines: tuple, incs: tuple, flags,
                system_out: Optional[list] = None, search_out: Optional[dict] = None) -> tuple:
    """``(each project file it read: its signature, the project's text)`` of ``main``'s device-side
    translation unit for ``arch`` (``nvcc -E`` with the build's flags, defines and -I dirs). The
    text is None when nvcc cannot preprocess it or a path is not one its shell keeps whole; the
    signatures are None, so nothing is kept, then and when a project file was written during
    the run or asks ``__has_include`` (a header that appears later changes the answer).
    ``system_out`` collects ``(spelling, path, signature)`` for each system and toolkit header the
    run read, which the signatures leave out; a signature is None for one written during it.
    ``search_out`` gets the host compiler's own search list (``-Xcompiler -v``, which changes
    no text): ``dirs`` it searched and ``absent`` ones it skipped for not existing."""
    from ... import nvtools
    from ...entries import _CLOSURE_SETTLE_NS, _written_since
    from ...toolbox import visible_path
    from ...trace_scan import _header_search_refusal, _header_value_problem, _toolkit_roots
    inc = [a for d in incs for a in ("-I", d)]
    if not arch or flags is None or _header_value_problem(main) \
            or _header_search_refusal(list(flags) + inc) is not None:
        return None, None
    # -E leaves out the arch macros the cubin compile defines, which can guard a kernel's body
    macros = nvtools.arch_feature_defines(arch, list(flags))
    if macros is None:
        return None, None
    t0 = time.time_ns() - _CLOSURE_SETTLE_NS
    # nvcc refuses its own -MD beside -E, and it only says where a build writes its rule
    argv = [nvtools.tool_path("nvcc"), "-E", "-arch=" + arch, *macros,
            *nvtools.without_dependency_flags(list(flags)),
            *(["-Xcompiler", "-v"] if search_out is not None else []),
            *["-D" + t for t in defines], *inc, *nvtools.server_flags(), main]
    if nvtools.nvcc_argv_refusal(argv) is not None:
        return None, None
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=120,
                            env=nvtools._tool_env())
    except (OSError, subprocess.SubprocessError):
        return None, None
    if cp.returncode != 0:
        return None, None
    read: dict = {}
    command_line: dict = {}
    current = None
    if search_out is not None:
        search_out.update(_host_search(cp.stderr), cwd=os.getcwd())
    system = tuple(os.path.realpath(r) + os.sep for r in _toolkit_roots())
    deps: dict = {}
    lines: list = []
    seen_system: set = set()
    # each name resolved once (visible_path keeps its answer in ``seen``): a header's name comes
    # back in a marker after every include it makes
    seen: dict = {}
    keep = False
    for line in cp.stdout.split("\n"):
        m = _LINEMARK.match(line)
        if m is None:
            if keep:
                lines.append(line)
            continue
        # a #line can name any path: one outside this person's read jail is no file, unlooked-at,
        # whether it exists or not (toolbox.visible_path)
        f = visible_path(m.group(1), seen)
        if search_out is not None and not m.group(1).startswith("<") and f is not None:
            read[m.group(1)] = None
            if current == "<command-line>" and " 1" in line[m.end():]:
                command_line[m.group(1)] = None
        current = m.group(1)
        # gcc's flag 3 marks a system header; the toolkit's come through -I
        keep = f is not None and " 3" not in line[m.end():] and not f.startswith(system) \
            and os.path.isfile(f)
        if keep and f not in deps:
            deps[f] = _file_sig(f)
        # gcc flags a project line that expands a system macro (NULL) as system too; such a file
        # is the project's, held by its signature and names, never a system root
        elif not keep and f is not None and system_out is not None and f not in seen_system \
                and f not in deps and os.path.isfile(f):
            seen_system.add(f)
            system_out.append((m.group(1), f, None if _written_since(f, t0) else _file_sig(f)))
    text = ("\n".join(lines).replace("__attribute__((global))", "__global__")
            .replace("__attribute__((shared))", "__shared__"))
    if search_out is not None:
        search_out.update(read=list(read), command_line=list(command_line))
    # a __has_include in a project file: its places are watched (_unit_probes) when the caller
    # asks for them, and without that nothing says what may appear
    asks = search_out is None and any(b"__has_include" in (_read_bytes(f) or b"") for f in deps)
    if asks or any(sig is None or _written_since(f, t0) for f, sig in deps.items()):
        return None, text
    return deps, text


_SKIPPED_DIR = re.compile(r'ignoring nonexistent directory "(.*)"\Z')
# a second spelling of a directory already searched, which a retargeted link can make another
_DUPLICATE_DIR = re.compile(r'ignoring duplicate directory "(.*)"\Z')


def _host_search(stderr: str) -> dict:
    """The directories a gcc or clang ``-v`` run says it searched (both its lists, and the second
    spellings it dropped as duplicates), and the ones it skipped for not existing; no ``dirs``
    when it printed no search list."""
    dirs, dupes, absent, listing = [], [], [], False
    for line in stderr.splitlines():
        m = _SKIPPED_DIR.match(line)
        d = _DUPLICATE_DIR.match(line)
        if m:
            absent.append(m.group(1))
        elif d:
            dupes.append(d.group(1))
        elif line.startswith("#include ") and line.endswith("search starts here:"):
            listing = True
        elif line.startswith("End of search list."):
            listing = False
        elif listing and line.startswith(" "):
            dirs.append(line.strip())
    return {"dirs": dirs + dupes if dirs else [], "absent": absent}


def _read_bytes(path: str) -> Optional[bytes]:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def kernel_definition(path: str, kernel: str, unit: Optional[tuple] = None, *,
                      src: Optional[str] = None) -> Optional[str]:
    """The text of ``kernel``'s definitions, prototypes left out, or None when none is found: in
    ``path``, or with ``unit`` (:func:`build_unit`) in the project's text of the translation unit
    as the build preprocesses it, where a define's rename, an ``#if`` and a body's own
    ``#include`` are resolved. ``src``: that text (:func:`unit_text`), when a caller asking about
    several kernels of one unit read it once."""
    if src is None:
        src = read_source_text(path) if unit is None else unit_text(unit)
    if src is None:
        return None
    return "\n".join(text for text, body in kernel_region_parts(src, kernel) if body) or None


def read_source_text(src_path: str) -> Optional[str]:
    try:
        with open(src_path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _signature_end(src: str, start: int, end: int) -> int:
    """Index of the first `{` or `;` outside parens (`int n = int{0}` is no body), else `end`."""
    depth = 0
    for k in range(start, end):
        c = src[k]
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(depth - 1, 0)
        elif c in "{;" and depth == 0:
            return k
    return end


def kernel_region_text(src: str, kernel: str) -> str:
    return "\n".join(text for text, _body in kernel_region_parts(src, kernel))


def kernel_region_parts(src: str, kernel: str) -> List[Tuple[str, bool]]:
    """Each declaration of `kernel` -> (text, is_body); a prototype's text can hold a brace too."""
    # Comments, strings and `#if 0` bodies are not code; a lone CR ends a line, as nvcc reads it.
    src, uneven = _blank_inactive_branches(
        _blank_comments_and_literals(src.replace("\r\n", "\n").replace("\r", "\n")))
    # A directive's braces are not the code's (`#define CLOSE }`): braces come from
    # this copy, the text from `src`.
    code = _DIRECTIVE.sub(lambda m: re.sub(r"[{}]", " ", m.group()), src)
    starts = [m.start() for m in re.finditer(r"__global__\s", src)]
    # `name(` or `name<T>` in the signature, never a device-side launch `name<<<...>>>`.
    pat = re.compile(r"\b" + re.escape(kernel) + r"\s*(?:\(|<(?!<))")
    out = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(src)
        head_end = _signature_end(code, start, end)
        if not pat.search(src, start, head_end):
            continue
        if head_end == end or src[head_end] == ";":
            out.append((src[start:head_end], False))
            continue
        depth, close = 0, end
        for k in range(head_end, end):
            c = code[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    close = k + 1
                    break
        # An undecidable conditional left the braces uneven: read on to the next kernel.
        # A longer window can only over-refuse.
        if any(s < close and e > head_end for s, e in uneven):
            close = end
        out.append((src[start:close], True))
    return out


def declares_extern_shared(region: str) -> bool:
    """Does the region declare `extern __shared__`? Unpreprocessed: a macro's `extern` is unseen."""
    code = _DIRECTIVE.sub(lambda m: ";" if _CONDITIONAL.match(m.group()) else " ", region)
    return any(_EXTERN_SHARED.search(text) is not None
               for text in [code] + _DIRECTIVE.findall(region))


def needs_dynamic_smem(src_path: str, kernel: str, unit: Optional[tuple] = None, *,
                       src: Optional[str] = None) -> Optional[bool]:
    """Does `kernel` declare `extern __shared__`? Read in its definition
    (:func:`kernel_definition`, ``src`` as it takes it); None when that cannot be read: then nobody
    can tell, and a zero-byte launch is refused, never assumed."""
    text = kernel_definition(src_path, kernel, unit, src=src)
    return None if text is None else declares_extern_shared(text)


# threadIdx.y/.z inside a subscript: `As[threadIdx.y][tx]`, not `threadIdx.y * blockDim.x`
_THREAD_IDX_YZ_SUB = re.compile(r"\[[^\]\n]*threadIdx\s*\.\s*[yz]\b[^\]\n]*\]")
_SHARED_TILE_2D = re.compile(r"__shared__[^;{}]*\[[^\]\n]*\]\s*\[[^\]\n]*\]")


def _needs_2d_block(src_path: str, kernel: str, unit: Optional[tuple] = None) -> bool:
    """Is `kernel` the shape the adapter's 1-D default block breaks?

    A heuristic needing both a 2-D static `__shared__` tile and threadIdx.y/.z
    in a subscript (sgemm_tiled: 16x1x1 runs, 32x1x1 faults). A false positive
    costs one explicit `block`; the false negative was an opaque GPU fault."""
    return region_needs_2d_block(kernel_definition(src_path, kernel, unit) or "")


def region_needs_2d_block(region: str) -> bool:
    return bool(_THREAD_IDX_YZ_SUB.search(region) and _SHARED_TILE_2D.search(region))


# The artifact document is the whole split (11 MB for llm.c) and a ktime press
# parsed it two or three times, so its small facts are cached by file identity.
# Every writer replaces the file (a new inode), so a rebuild is read again.
_ART_FACTS: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
_ART_FACTS_LOCK = forksafe.fresh(threading.Lock())
_ART_FACTS_MAX = 32


# A build also writes those facts beside the artifact, in its work dir, bound to the sha it
# proves for the file (versions.record_proof), so the first read after a build (the one the
# memo above always misses) skips the parse: 1.1-1.4 s for the 48 MB llama1b megakernel.
FACTS_FILE = "artifact_facts.json"
FACTS_SCHEMA = "kscope-artifact-facts@1"


def facts_of(doc) -> dict:
    """The facts _artifact_facts keeps, from a parsed artifact document. ``blocks`` is the
    build's count of __sass__ blocks. ``compiled_out`` is set only when every block compiled out
    (inline_sass_build.mark_compiled_out), and ``blocks`` is then 0, although the source still
    holds the blocks."""
    facts = {"is_dict": isinstance(doc, dict), "names": [], "blocks": None, "compiled_out": None,
             "cubin_recorded": False, "cubin_sha256": None, "arch": None, "nvcc_flags": None}
    if facts["is_dict"]:
        if isinstance(doc.get("arch"), str):
            facts["arch"] = doc["arch"]
        if isinstance(doc.get("nvcc_flags"), list):
            facts["nvcc_flags"] = [str(f) for f in doc["nvcc_flags"]]
        from ...import_artifact import is_import
        imp = doc.get("import") if is_import(doc) else None
        if "cubin_sha256" in doc:
            facts["cubin_recorded"] = True
            facts["cubin_sha256"] = doc["cubin_sha256"]
        elif isinstance(imp, dict) and "cubin_sha256" in imp:
            # A re-import cut off after its cubin swap must read as unfinished too.
            facts["cubin_recorded"] = True
            facts["cubin_sha256"] = imp["cubin_sha256"]
        fns = doc.get("functions")
        facts["names"] = ([k for k in fns if isinstance(k, str)] if isinstance(fns, dict) else [])
        blob = doc.get("inline_sass") if "inline_sass" in doc else doc
        if isinstance(blob, dict):
            for key in ("blocks", "compiled_out"):
                try:
                    facts[key] = int(blob.get(key) or 0)
                except (TypeError, ValueError):
                    facts[key] = 0
    return facts


def facts_record(doc, artifact_sha256: str, artifact_bytes: int) -> bytes:
    """The facts file a writer puts beside the artifact whose bytes (``versions._canonical``
    of ``doc``) hash to artifact_sha256. The facts are read from the same serialization, of the
    parts facts_of reads, so they equal a parse of the file: its keys sorted, tuples lists."""
    from ...versions import _canonical
    if isinstance(doc, dict):
        # only what facts_of reads: the function names, and of the inline SASS and import
        # blocks (every __sass__ block's text, the import's paths) the fields it takes
        doc = {k: doc[k] for k in _FACT_INPUTS if k in doc}
        if isinstance(doc.get("functions"), dict):
            doc["functions"] = dict.fromkeys(doc["functions"])
        for key, fields in (("inline_sass", ("blocks", "compiled_out")),
                            ("import", ("cubin_sha256",))):
            if isinstance(doc.get(key), dict):
                doc[key] = {f: doc[key][f] for f in fields if f in doc[key]}
    return json.dumps({"schema": FACTS_SCHEMA, "artifact_sha256": artifact_sha256,
                       "artifact_bytes": int(artifact_bytes),
                       "facts": facts_of(json.loads(_canonical(doc)))},
                      sort_keys=True).encode("utf-8")


# the top-level keys facts_of reads ("blocks" and "compiled_out" without an inline_sass block)
_FACT_INPUTS = ("arch", "nvcc_flags", "origin", "import", "cubin_sha256", "functions",
                "inline_sass", "blocks", "compiled_out")


def _recorded_facts(path: str, workdir: Optional[str], size: int, name: str,
                    sha: Optional[str] = None) -> Optional[dict]:
    """The facts kernel ``name``'s build recorded for the artifact at path, when the record is
    bound to the file's current bytes (a stale, malformed or symlinked record reads as absent).
    ``sha``: those bytes' known hash (an immutable version item's), else a proof's. The proof may
    be of the document's canonical content, which another writer's file of the same content
    shares in another layout, so the record also names the size of the bytes it describes."""
    if not workdir:
        return None
    from ... import versions
    from ...nofollow import read_bytes_nofollow
    sha = sha or versions.proven_sha(path)
    if not sha:
        return None
    try:
        rec = json.loads(read_bytes_nofollow(os.path.join(workdir, name, FACTS_FILE)))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    facts = rec.get("facts")
    if (rec.get("schema") != FACTS_SCHEMA or rec.get("artifact_sha256") != sha
            or rec.get("artifact_bytes") != size
            or not isinstance(facts, dict) or set(facts) != _FACT_KEYS):
        return None
    return facts


_FACT_KEYS = frozenset(facts_of({}))


def _artifact_facts(data_dir: str, name: str, workdir: Optional[str] = None) -> dict:
    """{is_dict, names, blocks, compiled_out, cubin_recorded, cubin_sha256, arch, nvcc_flags}
    of kernel ``name``'s current artifact; with ``workdir``, its build's record of them when
    that is bound to the file's bytes, else the parse.

    A build records the cubin sha at the top, a DSL import in its `import`
    block; cubin_recorded False is an artifact older than that record."""
    from ... import items, versions
    from ...statkey import from_stat
    path = versions.artifact_path(data_dir, name)
    sig = from_stat(os.stat(path))          # OSError for a missing artifact, as the callers expect
    with _ART_FACTS_LOCK:
        hit = _ART_FACTS.get(path)
        if hit is not None and hit[0] == sig:
            _ART_FACTS.move_to_end(path)
            return hit[1]
    # The store answers with its working version's file, whose bytes its descriptor hashes.
    known = None
    if workdir and not versions.writes_plain_artifact(data_dir):
        desc = versions.alias_descriptor(data_dir, name + ".json")
        if desc is not None and versions.resource_path(data_dir, desc, "artifact") == path:
            known = (desc.get("hashes") or {}).get("artifact_sha256")
    # The record names the JSON's length, and a version's artifact may be stored gzip-encoded.
    # Its trailer's claim is enough here: the sha binds the content, and the length only tells
    # apart two layouts of it, so a false claim at worst costs the parse below.
    facts = _recorded_facts(path, workdir, items.payload_claimed_size(path), name, known)
    if facts is None:
        with open(path, "rb") as f:
            try:
                facts = facts_of(json.load(items.payload_stream(f)))
            except (EOFError, zlib.error) as exc:      # a damaged encoding reads as damaged JSON
                raise ValueError(f"a gzip-encoded payload is damaged: {exc}") from exc
    with _ART_FACTS_LOCK:
        _ART_FACTS[path] = (sig, facts)
        _ART_FACTS.move_to_end(path)
        while len(_ART_FACTS) > _ART_FACTS_MAX:
            _ART_FACTS.popitem(last=False)
    return facts


def artifact_function_names(cfg: _OpConfig, name: str) -> list:
    from ... import versions
    try:
        facts = _artifact_facts(cfg.data_dir, name, cfg.workdir)
        if not facts["is_dict"]:
            # raises what the uncached read raised
            versions.read_artifact(cfg.data_dir, name).get("functions")
    except (OSError, ValueError, TypeError):
        return []
    return list(facts["names"])


def cubin_function_names(cubin_path: str) -> list:
    """The launchable symbols of a built cubin.

    A pending-window run uses these: the artifact of record is the previous
    build, whose names a signature change has made wrong."""
    try:
        from ...entries import entry_catalog
        with open(cubin_path, "rb") as f:
            return [e["symbol"] for e in entry_catalog(f.read())
                    if isinstance(e.get("symbol"), str)]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def source_base_name(spelling: str) -> str:
    """`ns::k<float>(float*, int)` -> `k`, dropping template args by depth and a return type."""
    s = str(spelling).split("(", 1)[0]
    depth, out = 0, []
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    name = "".join(out).split("::")[-1].strip()
    return name.split()[-1] if name else name


def _named_like(artifact_functions, kernel: str) -> list:
    """The artifact symbols other than `kernel` whose demangled base name is `kernel`."""
    fns = [f for f in (artifact_functions or []) if f != kernel]
    try:
        from ...entries import demangle
        dem = demangle(fns) if fns else {}
    except Exception:
        dem = {}
    return [f for f in fns if source_base_name(dem.get(f, f)) == kernel]


def launch_spec_key(store: dict, artifact_functions, kernel: str) -> str:
    """The launch-spec store key for `kernel`, the same for read and write.

    The artifact symbol whose demangled base name is `kernel` when exactly one
    matches, else the source name; the symbol wins over a stale by-name entry."""
    same = _named_like(artifact_functions, kernel)
    exact = same[0] if len(same) == 1 else None
    for cand in ([exact] if exact else []) + [kernel]:
        if cand in store:
            return cand
    return exact or kernel


def _instance_symbol(artifact_functions, kernel: str, symbol) -> Optional[str]:
    """`symbol` when it is one of several artifact symbols named `kernel`, else None.

    Across template instantiations the source name would hand one's remembered
    block to another, so such a selection keys by its own symbol."""
    if not symbol or symbol not in (artifact_functions or ()):
        return None
    same = _named_like(artifact_functions, kernel)
    return symbol if len(same) > 1 and symbol in same else None


_ABI_TAG = re.compile(r"\[abi:[^\]]*\]")


def _demangled_function_name(sym: str) -> Optional[str]:
    """c++filt's unqualified name for the function `sym` encodes, or None."""
    from ...entries import demangle, parse_demangled
    sig = parse_demangled(demangle([sym])[sym])
    if sig is None:
        return None
    return _ABI_TAG.sub("", sig["qualified_name"]).split("::")[-1] or None


def _mangled_function_name(sym: str) -> Optional[str]:
    """The unqualified function name of an Itanium symbol, or None (entries.itanium_name)."""
    from ...entries import itanium_name
    return itanium_name(sym)


def source_kernel_candidates(want: str, available: list) -> list:
    """A client `kernel` spelling (mangled or not) -> the matching source `__global__` names."""
    if want in available:
        return [want]
    avail = set(available)
    tail = want.split("(")[0].strip().split("<")[0].split("::")[-1].strip()
    if tail in avail:
        return [tail]
    # Itanium mangling names one function and its structure says which: a namespace
    # or template argument sharing a kernel's name is not a candidate.
    fn = _mangled_function_name(want)
    if fn is None and want.startswith("_Z"):
        fn = _demangled_function_name(want)
    if fn is not None:
        return [fn] if fn in avail else []
    # Neither answers: every length-prefixed identifier the source declares is a candidate.
    idents, i = [], 0
    while i < len(want):
        m = re.compile(r"\d+").match(want, i)
        if not m:
            i += 1
            continue
        n = int(m.group(0))
        s = m.end()
        if 0 < n <= len(want) - s:
            idents.append(want[s:s + n])
            i = s + n
        else:
            i = s
    return sorted({k for k in idents if k in avail})


class TemplateDefs:
    """The source's template kernels, read at most once, on first call; unreadable means empty."""

    def __init__(self, src_path: str, includes, **kw):
        # ``kw``: list_kernel_defs keywords besides the include dirs (buildmemo.discovery_kw)
        self._src, self._kw = src_path, dict(kw, includes=includes)
        self.read = None

    def __call__(self) -> list:
        if self.read is None:
            from ...gdb_validate import list_kernel_defs
            try:
                self.read = list_kernel_defs(self._src, templates=True, **self._kw)
            except Exception:           # noqa: BLE001
                self.read = []
        return self.read


def pick_trace_kernel(want: str, available: list, template_defs=None):
    """The one source-level kernel `want` names -> (kernel, None), or (None, refusal).

    The name becomes an artifact filename, so it must exist in the source. A
    template kernel runs as one instantiation: `template_defs` is asked only when
    no plain kernel matches, and a mangled instantiation then picks the template."""
    cands = source_kernel_candidates(want, available)
    if not cands and template_defs is not None:
        templates = list(dict.fromkeys(n for n, _ in template_defs()))
        tc = source_kernel_candidates(want, templates)
        if len(tc) == 1 and want.startswith("_Z"):
            return tc[0], None
        if tc:
            return None, codeless_refusal(200, "request",
                                  f"kernel {want!r} names the template {tc[0]!r}, and a trace runs "
                                  "ONE instantiation of it: send that instantiation's mangled "
                                  "cubin symbol (the name the SASS pane lists) as 'kernel'",
                                  kernels=available, templates=templates)
    if len(cands) != 1:
        return None, codeless_refusal(200, "request",
                              f"kernel {want!r} does not match a "
                              "__global__ kernel name in the source"
                              + (f" unambiguously (it could be "
                                 f"{cands})" if cands else ""), kernels=available)
    return cands[0], None


def no_trace_source(name: str) -> dict:
    return {"ok": False, "stage": "request", "code": "unknown_artifact",
            "error": f"unknown name {name!r}: POST /api/recompile first"}

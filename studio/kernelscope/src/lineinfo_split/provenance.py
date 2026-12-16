"""SASS provenance: each SASS row's inline source stack and its place in every group of rows
sharing one of its frames (docs/SASS_PROVENANCE.md).

The agent-side twin of ``webui/srcstack.js``: make_resolver, anchors_of, chain_of, frames_of,
canon_parts, key_of and index copy its rules line for line, JavaScript truthiness and spelling
included; ``tests/test_provenance_parity.py`` runs srcstack.js under node and requires identical
results. ``build`` drops the dead tail as the SASS pane does (``sass_tail.py``) and returns the
``kernelscope/sass-provenance@2`` document; ``render_text`` renders it. Pure stdlib, no I/O.
"""
from __future__ import annotations

import bisect
import difflib
import re
from typing import Callable, Dict, List, Optional, Tuple

from . import sass_tail
from .sassrange import opcode_counts
from .jsvalue import (UNDEF, _WS, _SAFE, _get, _nullish, _truthy, _or,
                      _js_str, _num, _at, _to_number, _gt, _strict_eq, _trim,
                      _digits, _length, _plain)

__all__ = ["SCHEMA", "ARTIFACT_SCHEMA", "CAP", "BY", "ProvenanceError",
           "ui_context", "make_resolver", "anchors_of", "chain_of",
           "frames_of", "primary_of", "canon_parts", "key_of", "index",
           "Index", "build", "render_text", "line_resolver"]

SCHEMA = "kernelscope/sass-provenance@2"
ARTIFACT_SCHEMA = "lineinfo-split/artifact@1"
#: index entries (row x distinct frame key), srcstack.js CAP; read at call time (tests lower it)
CAP = 400000
BY = ("part", "line")


def rows_error(rows) -> Optional[str]:
    """Why ``rows`` is not ``[lo, hi]`` (idx, hi exclusive), or None."""
    if rows is None:
        return None
    ok = (isinstance(rows, (list, tuple)) and len(rows) == 2
          and all(isinstance(v, int) and not isinstance(v, bool) for v in rows)
          and 0 <= rows[0] < rows[1])
    return None if ok else (f"rows must be [lo, hi]: instruction idx, 0-based, "
                            f"0 <= lo < hi (hi exclusive), not {rows!r}")

#: srcstack.js lineMapOf: /^\s*#\s*(?:line\s+)?(\d+)(?:\s|$)/ (\d is ASCII)
_DIRECTIVE = re.compile(_WS + "*#" + _WS + "*(?:line" + _WS + "+)?([0-9]+)(?:"
                        + _WS + r"|\Z)")


def _base_of(p) -> str:
    return _js_str(_or(p, "")).split("/")[-1]


def ui_context(artifact: dict, rows: list, plain: bool = False) -> dict:
    """``make_resolver`` kwargs the web UI builds: ``files`` (else one main
    ``<kernel or "source">.cu`` of the top-level sources, app.js deriveFiles), ``libfiles``
    (embedded library headers) and ``anchors`` (``anchors_of(rows)``)."""
    files = artifact.get("files")
    if not (isinstance(files, list) and files) and artifact.get("origin") == "import":
        # an imported artifact never gets an invented .cu
        files = [{"path": "(no source shipped)", "orig_source": "", "read_only": True,
                  "lang": "plaintext", "placeholder": True}]
    if not (isinstance(files, list) and files):
        main = {"path": _js_str(_or(_get(artifact, "kernel"), "source")) + ".cu"}
        for k in ("orig_source", "split_source"):
            if k in artifact:
                main[k] = artifact[k]
        files = [main]
    libfiles = []
    for f in artifact.get("library_files") or []:
        lib = {"library": True}
        for k, src in (("path", "path"), ("orig_source", "source")):
            if _get(f, src) is not UNDEF:
                lib[k] = f[src]
        libfiles.append(lib)
    return {"files": files, "libfiles": libfiles, "data": artifact,
            "plain": plain, "anchors": anchors_of(rows)}


def _main_of(data):
    """srcstack.js mainOf: the main file's path; a part without ``file`` belongs to it."""
    files = _get(data, "files")
    if _truthy(files) and _truthy(_length(files)):
        return _get(_or(_at(files, 0), {}), "path")
    return _js_str(_or(_get(data, "kernel"), "source")) + ".cu"


def make_resolver(files: list, libfiles: list, data: Optional[dict],
                  plain: bool = False,
                  anchors: Optional[Dict[str, object]] = None
                  ) -> Callable[[dict], dict]:
    """srcstack.js makeResolver: ``resolve(frame)`` -> a new dict with ``source``, ``shown``,
    ``part``, ``text`` and ``ambiguous`` for an ambiguous basename.

    The rule (docs/SASS_PROVENANCE.md "Resolving a frame"):
     1. the owner is the one loaded file with the frame's basename; none keeps the frame's own
        line; several, or a project basename the SASS also gives a library file, is ambiguous.
     2. a project frame of a file the producer stamps ``line_numbers_unknown`` (a #line makes
        its numbers unplaceable) is placed by no line, in plain mode too: no src_line, no part,
        shown None. Otherwise a project frame without
        ``src_line`` maps its line through the split source's #line directives and line_map;
        the row anchor overrides.
     3. a frame without a ``part`` field (older producer) takes the non-synthetic part of its
        split line; ``part: null`` is the producer's answer and is kept.
     4. a part fixes ``src_line`` to its first original line.
     5. shown = src_line, else the frame's line for a library header or plain mode, else None.

    An imported artifact (docs/IMPORT_BINARY.md §6) matches exact display paths, all plain."""
    anchors = anchors or {}
    imported = _strict_eq(_get(_or(data, {}), "origin"), "import")
    plain = bool(plain) or imported
    line_maps: Dict[int, dict] = {}
    lines_memo: Dict[int, List[str]] = {}
    part_map: List[Optional[dict]] = [None]
    bases = [((_js_str(_or(_get(f, "path"), "")) if imported else _base_of(_get(f, "path"))), f)
             for f in list(files) + list(libfiles)]
    owners_memo: Dict[str, list] = {}

    def owners(file) -> list:
        if not isinstance(file, str):     # a basename is a string: no owner
            return []
        out = owners_memo.get(file)
        if out is None:
            out = owners_memo[file] = [f for b, f in bases if b == file]
        return out

    colliding: List[Optional[set]] = [None]

    def collides(file) -> bool:
        """A project basename ``library_files_index`` also lists: indistinguishable, so the
        producer links neither (pipeline._collect_library_files)."""
        if colliding[0] is None:
            project = {_base_of(_get(f, "path")) for f in files}
            idx = _get(_or(data, {}), "library_files_index")
            colliding[0] = {
                _get(e, "path") for e in (idx if isinstance(idx, list) else [])
                if _truthy(e) and isinstance(_get(e, "path"), str)
                and _get(e, "path") in project}
        return isinstance(file, str) and file in colliding[0]

    def lines_of(source) -> List[str]:
        lines = lines_memo.get(id(source))
        if lines is None:
            lines = lines_memo[id(source)] = \
                _js_str(_or(_get(source, "orig_source"), "")).split("\n")
        return lines

    def line_map_of(source) -> dict:
        m = line_maps.get(id(source))
        if m is not None:
            return m
        m = line_maps[id(source)] = {}
        lm = _get(source, "line_map")
        same = _strict_eq(_get(source, "split_source"),
                          _get(source, "orig_source"))
        logical = 1
        split = _js_str(_or(_get(source, "split_source"), ""))
        for i, text in enumerate(split.split("\n")):
            directive = _DIRECTIVE.match(text)
            if directive:
                logical = _digits(directive.group(1))
                continue
            if logical not in m:
                m[logical] = {"split_line": i + 1,
                              "src_line": (_at(lm, i) if _truthy(lm)
                                           else (i + 1 if same else None))}
            logical += 1
            if type(logical) is int and logical > _SAFE:
                logical = float(logical)        # logical++ on a double
        return m

    def part_map_of(d) -> dict:
        # never a synthetic part: inline-SASS glue no row may name
        if part_map[0] is None:
            main = _get(_or(files[0] if files else UNDEF, {}), "path")
            part_map[0] = {
                _js_str(_or(_get(p, "file"), main)) + ":"
                + _js_str(_get(p, "out_line")): i
                for i, p in enumerate(_or(_get(d, "parts"), []))
                if not _nullish(p) and not _truthy(_get(p, "synthetic"))}
        return part_map[0]

    def resolve(frame) -> dict:
        f = dict(frame) if isinstance(frame, dict) else {}
        own = owners(_get(f, "file"))
        f["source"] = (own[0] if len(own) == 1
                       and not collides(_get(f, "file")) else None)
        if f["source"] is None:
            if not own:
                f["shown"] = _get(f, "line")
            else:
                f["ambiguous"] = True
            return f
        source = f["source"]
        d = _or(data, {})
        if not _truthy(_get(source, "library")) and _truthy(_get(source, "line_numbers_unknown")):
            f["src_line"] = f["part"] = f["shown"] = None
            f["text"] = "source mapping unavailable"
            return f
        if (_nullish(_get(f, "src_line")) and not _truthy(_get(source, "library"))
                and not plain):
            f.update(line_map_of(source).get(_num(_get(f, "line"))) or {})
            anchor = anchors.get(_js_str(_get(f, "file")) + ":"
                                 + _js_str(_get(f, "line")))
            if not _nullish(anchor):
                f["src_line"] = anchor
        # A null part is the producer's verdict and stays; only a frame with no part field
        # (an older producer) looks one up.
        if _get(f, "part") is UNDEF and not plain:
            f["part"] = part_map_of(d).get(
                _js_str(_get(source, "path")) + ":"
                + _js_str(_or(_get(f, "split_line"), _get(f, "line"))), UNDEF)
        if _nullish(_get(f, "part")):
            f["part"] = None
        parts = _get(d, "parts")
        if f["part"] is not None and _truthy(parts) \
                and _truthy(_at(parts, f["part"])):
            f["src_line"] = _get(_at(parts, f["part"]), "start_line")
        src_line = _get(f, "src_line")
        f["shown"] = src_line if not _nullish(src_line) else (
            _get(f, "line") if _truthy(_get(source, "library")) or plain
            else None)
        f["text"] = ("source mapping unavailable" if _nullish(f["shown"]) else
                     _or(_at(lines_of(source), _to_number(f["shown"]) - 1), ""))
        return f

    return resolve


def line_resolver(artifact: dict, function: Optional[str] = None
                  ) -> Callable[[object, object], Optional[int]]:
    """``shown(file, line)``: a line-table line (split-source numbering) as the user's own
    line, or None. ``function`` names the listing whose row anchors apply. For tools that name
    rows by line-table line (ktime_check once read line 2102 of a 1057-line file).

    ``shown.in_project(file)`` says whether a basename names one of the user's project files,
    placeable or not (two project files may share it, or a library header too), so a caller can
    tell a row inlined from a CUDA or library header from a row of the user's (a
    header's line 439 was named as the user's). A project row ``shown`` cannot place stays
    unplaced: its line-table line is the split copy's."""
    from .pipeline_rows import cubin_lines_are_nvccs
    fns = artifact.get("functions") if isinstance(artifact, dict) else None
    listing = _get(fns.get(function), "split_insns") \
        if isinstance(fns, dict) and function in fns else None
    # a quick build's cubin carries nvcc's lines, which plain lineinfo shows as they are
    resolve = make_resolver(**ui_context(
        artifact, listing if isinstance(listing, list) else [], cubin_lines_are_nvccs(artifact)))

    def shown(file, line) -> Optional[int]:
        got = resolve({"file": file, "line": line}).get("shown")
        if isinstance(got, float) and got.is_integer():
            got = int(got)
        return got if isinstance(got, int) and not isinstance(got, bool) else None

    ctx = ui_context(artifact, [], False)
    imported = _strict_eq(_get(artifact, "origin"), "import")
    # the keys make_resolver matches a frame's file against, for the project's own files only
    project = {(_js_str(_or(_get(f, "path"), "")) if imported else _base_of(_get(f, "path")))
               for f in ctx["files"] if isinstance(f, dict)}

    def in_project(file) -> bool:
        return isinstance(file, str) and file in project
    shown.in_project = in_project
    return shown


def anchors_of(rows) -> Dict[str, object]:
    """srcstack.js anchorsOf: per ``file:line`` key, the ``src_line`` of its first row with one."""
    out: Dict[str, object] = {}
    for ins in rows or []:
        if (not _truthy(ins) or not _nullish(_get(ins, "label"))
                or _nullish(_get(ins, "file")) or _nullish(_get(ins, "line"))):
            continue
        k = _js_str(ins["file"]) + ":" + _js_str(ins["line"])
        if not _nullish(_get(ins, "src_line")) and k not in out:
            out[k] = ins["src_line"]
    return out


def _is_glue(f) -> bool:
    """srcstack.js isGlue: ``!!(f && f.glue)``."""
    return _truthy(f) and _truthy(_get(f, "glue"))


def chain_of(ins: dict) -> list:
    """srcstack.js chainOf: the raw inline chain, deepest first (``inline_frames``, else legacy
    ``inline`` pairs), without the frames marked ``glue`` (the marker loop's calls)."""
    fr = _get(ins, "inline_frames")
    if _truthy(fr) and _truthy(_length(fr)):
        if isinstance(fr, list) and any(_is_glue(f) for f in fr):
            return [f for f in fr if not _is_glue(f)]
        return fr
    return [{"file": _at(p, 0), "line": _at(p, 1)}
            for p in _or(_get(ins, "inline"), [])]


def frames_of(ins: dict, resolve) -> List[dict]:
    """srcstack.js framesOf: resolved frames, deepest first; else the row's own attribution."""
    raw = chain_of(ins)
    if isinstance(raw, list) and raw:
        return [resolve(fr) for fr in raw]
    own = primary_of(ins, resolve)
    return [own] if own is not None else []


def primary_of(ins: dict, resolve) -> Optional[dict]:
    """srcstack.js primaryOf: the row's own attribution as a frame, or None without lineinfo
    (the project line that called a header, when the pipeline attributed it project-first)."""
    if _nullish(_get(ins, "file")) or _nullish(_get(ins, "line")):
        return None
    return resolve({"file": ins["file"], "line": ins["line"],
                    "src_line": _get(ins, "src_line"),
                    "part": _get(ins, "part")})


def canon_parts(data) -> Dict[int, int]:
    """srcstack.js canonParts: parts over the identical ``(file, start_off, end_off)`` map to
    the smallest id; an empty span is its own."""
    m: Dict[int, int] = {}
    if not _truthy(data):
        return m
    first: Dict[str, int] = {}
    main = _main_of(data)
    for i, p in enumerate(_or(_get(data, "parts"), [])):
        if not _truthy(p) or not _gt(_get(p, "end_off"), _get(p, "start_off")):
            m[i] = i
            continue
        k = (_js_str(_or(_get(p, "file"), main)) + "\u0000"
             + _js_str(_get(p, "start_off")) + ":" + _js_str(_get(p, "end_off")))
        first.setdefault(k, i)
        m[i] = first[k]
    return m


def key_of(f: dict, mode: str, canon: Optional[Dict[int, int]]) -> str:
    """srcstack.js keyOf: ``p:<part>`` (canonical id, mode ``part``), ``l:<path>:<line>``
    (an original line) or ``r:<file>:<line>`` (unmapped SASS location)."""
    part = _get(f, "part")
    if mode != "line" and not _nullish(part):
        k = _num(part)
        return "p:" + _js_str(canon[k] if canon and k in canon else part)
    source, shown = f.get("source"), _get(f, "shown")
    if source is not None and not _nullish(shown):
        return "l:" + _js_str(_get(source, "path")) + ":" + _js_str(shown)
    return "r:" + _js_str(_get(f, "file")) + ":" + _js_str(_get(f, "line"))


class Index:
    """srcstack.js ``build`` over one listing; labels occupy positions but are never indexed."""

    def __init__(self, mode: str, stacks: dict, primaries: dict, groups: dict,
                 truncated: bool, entries: int):
        self.mode = mode
        self._stacks = stacks            # i -> [(frame, key)] outermost first
        self._primaries = primaries      # i -> the key of its own attribution
        self._groups = groups            # key -> [i ascending]
        self._own: Dict[str, int] = {}
        self.truncated = truncated
        self.entries = entries

    def indexed(self, i: int) -> bool:
        return i in self._stacks

    def stack(self, i: int) -> List[dict]:
        """``[{f, key, depth, rank, of}]`` OUTERMOST first."""
        return [{"f": f, "key": key, "depth": depth, "rank": self.rank(i, key),
                 "of": len(self._groups.get(key, ()))}
                for depth, (f, key) in enumerate(self._stacks.get(i, ()))]

    def group(self, key: str) -> List[int]:
        return self._groups.get(key, [])

    def keys(self) -> List[str]:
        return list(self._groups)

    def primary_key(self, i: int) -> Optional[str]:
        return self._primaries.get(i)

    def own(self, key: str) -> int:
        n = self._own.get(key)
        if n is None:
            n = self._own[key] = sum(1 for i in self._groups.get(key, ())
                                     if self._primaries.get(i) == key)
        return n

    def rank(self, i: int, key: str) -> int:
        g = self._groups.get(key)
        if not g:
            return 0
        j = bisect.bisect_left(g, i)
        return j + 1 if j < len(g) and g[j] == i else 0


def index(rows: list, frames: Callable[[dict], List[dict]],
          mode: str = "part", data: Optional[dict] = None,
          primary: Optional[Callable[[dict], Optional[dict]]] = None) -> Index:
    """srcstack.js build: every non-label row's stack and groups (a row joins a group once per
    key). ``primary`` gives the row's own frame, else the deepest; a primary key no chain frame
    has joins as the deepest entry. Stops at ``CAP`` entries and says so."""
    mode = "line" if mode == "line" else "part"
    canon = canon_parts(data)
    stacks: dict = {}
    primaries: Dict[int, str] = {}
    groups: Dict[str, List[int]] = {}
    entries, truncated = 0, False
    for i, ins in enumerate(rows):
        if not _truthy(ins) or not _nullish(_get(ins, "label")):
            continue
        fr = frames(ins)                       # deepest first
        st, seen = [], {}
        for d in range(len(fr) - 1, -1, -1):
            key = key_of(fr[d], mode, canon)
            st.append((fr[d], key))
            seen[key] = None
        pf = primary(ins) if primary is not None else None
        pk = key_of(pf, mode, canon) if pf is not None else (
            st[-1][1] if st else None)
        if pk is not None and pk not in seen:
            st.append((pf, pk))
            seen[pk] = None
        if entries + len(seen) > CAP:
            truncated = True
            break
        entries += len(seen)
        stacks[i] = st
        if pk is not None:
            primaries[i] = pk
        for key in seen:
            groups.setdefault(key, []).append(i)
    return Index(mode, stacks, primaries, groups, truncated, entries)


class ProvenanceError(ValueError):
    """A request the artifact cannot answer; ``code`` is the reason (bad_request,
    unsupported_schema, no_functions, function_required, unknown_function, no_listing,
    unknown_group) and ``choices`` the valid values where the set is closed."""

    def __init__(self, code: str, message: str, choices=None):
        super().__init__(message)
        self.code = code
        self.choices = list(choices) if choices is not None else None


def _addr(a) -> Optional[str]:
    """Lowercase hex, at least four digits (``0x0170``), as the SASS pane prints it."""
    if isinstance(a, float) and a.is_integer():
        a = int(a)
    if isinstance(a, bool) or not isinstance(a, int) or a < 0:
        return None
    return f"0x{a:04x}"


def _subexpr(parts: list, canon: Dict[int, int], part) -> Optional[str]:
    k = _num(part)
    p = _at(parts, canon[k] if k in canon else part)
    text = _get(p, "text")
    return text if isinstance(text, str) else None


def _frame_doc(e: dict, parts: list, canon: Dict[int, int]) -> dict:
    f = e["f"]
    source, shown = f.get("source"), _get(f, "shown")
    mapped = source is not None and not _nullish(shown)
    return {"depth": e["depth"], "file": _plain(_get(f, "file")),
            "line": _plain(_get(f, "line")),
            "path": _plain(_get(source, "path")) if source is not None else None,
            "shown": _plain(shown), "part": _plain(_get(f, "part")),
            "key": e["key"], "rank": e["rank"], "of": e["of"],
            "text": _trim(_js_str(f.get("text"))) if mapped else None,
            "subexpr": (_subexpr(parts, canon, f["part"])
                        if not _nullish(_get(f, "part")) else None)}


def _group_doc(key: str, rep: dict, n: int, direct: int, rows: List[int],
               parts: list, canon: Dict[int, int]) -> dict:
    kind = {"p": "part", "l": "line", "r": "raw"}[key[0]]
    part = (int(key[2:]) if kind == "part" and re.fullmatch(r"[0-9]+", key[2:])
            else None)
    line = rep["shown"] if kind != "raw" and rep["shown"] is not None \
        else rep["line"]
    return {"key": key, "kind": kind, "path": rep["path"], "file": rep["file"],
            "line": line, "part": part, "text": rep["text"],
            "subexpr": (_subexpr(parts, canon, part) if part is not None
                        else None),
            "n": n, "direct": direct, "rows": rows}


def _idx_spans(idxs) -> List[List[int]]:
    """Sorted idx values -> ``[[lo, hi], ...]`` runs, hi exclusive."""
    out: List[List[int]] = []
    for n in sorted(v for v in idxs if isinstance(v, int) and not isinstance(v, bool)):
        if out and n <= out[-1][1]:
            out[-1][1] = max(out[-1][1], n + 1)
        else:
            out.append([n, n + 1])
    return out


def _unknown_group(key: str, fn: str, by: str, keys: List[str],
                   largest: List[str], hidden: int = 0) -> ProvenanceError:
    near = difflib.get_close_matches(key, keys, n=3, cutoff=0.6)
    msg = (f"no group {key!r} in {fn} (by {by}); it has {len(keys)} group(s)"
           + (f", the largest {', '.join(largest[:8])}" if largest else "")
           + (f"; closest: {', '.join(near)}" if near else ""))
    if by == "part" and key.startswith("l:"):
        msg += ("; a line whose frames carry a sub-expression groups as "
                "p:<part> by part: try by line")
    elif by == "line" and key.startswith("p:"):
        msg += "; p: keys exist only by part"
    if hidden:
        msg += (f"; the {hidden} dead instruction(s) at the end are left "
                f"out, and tail keeps them")
    return ProvenanceError("unknown_group", msg, keys)


def _tail_flow(fn: dict, plain: bool):
    """The flow the UI hands SassTail: the split build's CFG. A plain ``orig_insns`` that reads
    differently from the split rows is its own stream, cut without that CFG."""
    flow = _get(fn, "flow")
    flow = None if _nullish(flow) else flow
    if not plain:
        return flow
    split, orig = _get(fn, "split_insns"), _get(fn, "orig_insns")
    if (isinstance(split, list) and isinstance(orig, list)
            and sass_tail.reads(orig) == sass_tail.reads(split)):
        return flow
    return None


def build(artifact: dict, function: Optional[str] = None, by: str = "part",
          plain: bool = False, key: Optional[str] = None,
          tail: bool = False, rows: Optional[Tuple[int, int]] = None,
          groups_only: bool = False, opcodes: bool = False) -> dict:
    """The ``kernelscope/sass-provenance@2`` document of one function.

    ``by``: ``part`` or ``line``; ``plain`` reads ``orig_insns``. ``key`` (an exact
    ``groups[].key``) keeps that group's rows and the group, with ``groups_total``; an unknown
    key raises ``unknown_group`` listing the valid keys. ``tail`` keeps the dead tail.
    ``rows`` ``(lo, hi)`` keeps idx in ``[lo, hi)`` (the UI's ``#`` is idx + 1);
    ``groups_only`` keeps no rows. ``opcodes`` counts kept rows by mnemonic under their own
    group (sums match sass_range {opcodes: true}); ``no_lineinfo`` and ``unindexed`` (past CAP)
    count the rest. Raises ``ProvenanceError``."""
    why = rows_error(rows)
    if why:
        raise ProvenanceError("bad_request", why, [])
    if by not in BY:
        raise ProvenanceError("bad_request",
                              f"by must be one of {', '.join(BY)}, not {by!r}",
                              BY)
    if not isinstance(artifact, dict):
        raise ProvenanceError("bad_request", "the artifact is not a JSON object")
    schema = artifact.get("schema")
    if schema != ARTIFACT_SCHEMA:
        said = ("has no schema" if schema is None
                else f"is {_js_str(schema)!r}")
        raise ProvenanceError(
            "unsupported_schema",
            f"the file's schema {said}: provenance reads {ARTIFACT_SCHEMA}, "
            "the artifact the lineinfo-split pipeline writes",
            [ARTIFACT_SCHEMA])
    fns = artifact.get("functions")
    names = list(fns) if isinstance(fns, dict) else []
    if not names:
        raise ProvenanceError("no_functions",
                              "the artifact has no functions (a build that "
                              "failed)", [])
    if function is None:
        if len(names) > 1:
            raise ProvenanceError(
                "function_required",
                f"the artifact has {len(names)} functions; name one: "
                + ", ".join(names), names)
        function = names[0]
    elif function not in fns:
        raise ProvenanceError(
            "unknown_function",
            f"no function {function!r} in the artifact; it has: "
            + ", ".join(names), names)
    window = tuple(rows) if rows is not None else None
    section = "orig_insns" if plain else "split_insns"
    listing = _get(fns[function], section)
    if not isinstance(listing, list):
        raise ProvenanceError("no_listing",
                              f"function {function} has no {section} listing")
    # cut the dead tail first, as SassTail does: a suffix, so every i and idx stays
    hidden = 0
    if not tail:
        cut = sass_tail.find(listing, _tail_flow(fns[function], plain))
        if cut is not None:
            listing, hidden = listing[:cut["arr"]], cut["insns"]

    ctx = ui_context(artifact, listing, plain)
    resolve = make_resolver(**ctx)
    idx = index(listing, lambda ins: frames_of(ins, resolve), mode=by,
                data=artifact, primary=lambda ins: primary_of(ins, resolve))
    parts = artifact.get("parts") if isinstance(artifact.get("parts"), list) \
        else []
    canon = canon_parts(artifact)

    docs: Dict[int, List[dict]] = {}
    rep: Dict[str, dict] = {}
    for i in range(len(listing)):
        if not idx.indexed(i):
            continue
        docs[i] = [_frame_doc(e, parts, canon) for e in idx.stack(i)]
        for fd in docs[i]:
            rep.setdefault(fd["key"], fd)
    order = sorted(idx.keys(), key=lambda k: (-len(idx.group(k)), k))
    groups = [_group_doc(k, rep[k], len(idx.group(k)), idx.own(k),
                         list(idx.group(k)), parts, canon) for k in order]
    if key is not None and key not in rep:
        raise _unknown_group(key, function, by, sorted(rep), order, hidden)
    wanted = set(idx.group(key)) if key is not None else None
    groups_total = len(groups)
    if key is not None and not opcodes:
        groups = [g for g in groups if g["key"] == key]
    kept = [i for i in docs if (wanted is None or i in wanted)
            and (window is None or _in_window(_get(listing[i], "idx"), window))]
    own: Dict[Optional[str], List[object]] = {}
    unindexed: List[object] = []
    if opcodes:
        for i in kept:
            own.setdefault(idx.primary_key(i), []).append(_plain(_get(listing[i], "sass")))
        groups = [g for g in groups if g["key"] in own]
        if idx.truncated:
            # rows past the CAP have no stack: counted, in no group
            unindexed = [_plain(_get(r, "sass")) for i, r in enumerate(listing)
                         if i not in docs and _truthy(r) and _nullish(_get(r, "label"))
                         and (window is None or _in_window(_get(r, "idx"), window))]
    if groups_only or opcodes:
        # a group's rows as idx spans (what `rows` asks back), or its opcodes
        for g in groups:
            pos = g.pop("rows")
            if opcodes:
                g["opcodes"] = opcode_counts(own[g["key"]])
            else:
                g["spans"] = _idx_spans(_get(listing[i], "idx") for i in pos)
            if g.get("subexpr") is not None:
                g["text"] = None
            del g["kind"], g["part"]
            if g.get("path") == g.get("file"):
                del g["path"]
    else:
        # a group's rows as the instruction index the row-reading tools use (sass_deps {idx}, one row of
        # sass_range as [idx, idx + 1]), never the listing position, which runs ahead of it after each label
        # (the reported case; @1 held positions as rows). A row with no integer idx is left out, as its spans leave it.
        for g in groups:
            g["idx"] = [x for x in (_get(listing[i], "idx") for i in g.pop("rows"))
                        if isinstance(x, int) and not isinstance(x, bool)]
    out_rows = [] if groups_only or opcodes else [
        {"i": i, "idx": _plain(_get(listing[i], "idx")),
         "addr": _addr(_get(listing[i], "addr")),
         "sass": _plain(_get(listing[i], "sass")),
         "primary_key": idx.primary_key(i), "stack": docs[i]} for i in kept]
    return {"schema": SCHEMA, "function": function, "by": by,
            "plain": bool(plain), "tail": bool(tail), "key": key,
            **({"groups_total": groups_total} if key is not None else {}),
            "instructions": sum(1 for r in listing if _truthy(r)
                                and _nullish(_get(r, "label"))),
            "tail_hidden": hidden,

            "indexed": len(docs), "truncated": idx.truncated,
            "rows": out_rows, "groups": groups,
            # only when asked: the default document stays byte for byte the same
            **({"window": list(window)} if window is not None else {}),
            **({"groups_only": True} if groups_only else {}),
            **({"opcodes": True, "no_lineinfo": opcode_counts(own.get(None, []))}
               if opcodes else {}),
            **({"unindexed": opcode_counts(unindexed)} if opcodes and idx.truncated else {})}


def _in_window(n, window) -> bool:
    return (not isinstance(n, bool) and isinstance(n, int)
            and window[0] <= n < window[1])


def _clip(text: Optional[str], n: int = 72) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _where(fd: dict) -> str:
    """``file:line`` as the source pane shows it; an unloaded frame is marked ``(raw)``."""
    if fd["key"].startswith("r:"):
        return fd["key"][2:] + "(raw)"
    shown = fd["shown"] if fd["shown"] is not None else fd["line"]
    return f"{_js_str(fd['file'])}:{_js_str(shown)}"


def render_lines(doc: dict) -> Tuple[list, list]:
    """``(lines, stacks)``: the compact listing. One line per row, ``idx  sass  S<n>``, and
    each distinct inline stack once in ``stacks``: its frames outermost › innermost with ``*`` on the
    one the row is attributed to, their group keys, and that frame's sub-expression or source text.
    A stack is told apart by its frames' keys, not their file:line text, which two sub-expressions of
    one line (by part) or two files of one basename share. ``lines`` is a list, so a reply pages
    between rows. The ranks k/N are left out: they differ per row, and the JSON rows keep them."""
    ids: dict = {}
    stacks: list = []
    out = []
    for r in doc["rows"]:
        n = r.get("idx")
        stack = r["stack"]
        if not stack:
            sid = "-"
        else:
            star = _primary_depth(r)
            which = (tuple(fd["key"] for fd in stack), star)
            sid = ids.get(which)
            if sid is None:
                own = stack[star if star is not None else -1]
                # by line a stack's key is the line, so its text is the line's: a sub-expression is one
                # row's part of it, which another row of the same stack need not share
                said = (own["text"] if doc.get("by") == "line" or own["subexpr"] is None
                        else own["subexpr"])
                sid = ids[which] = f"S{len(stacks) + 1}"
                stacks.append({"id": sid, "keys": list(which[0]),
                               "frames": " › ".join(_where(fd) + ("*" if fd["depth"] == star else "")
                                                    for fd in stack),
                               "text": _clip(said, 100) if said else None})
        out.append(f"{n if n is not None else '?':>5}  {r['sass'] or ''}  {sid}")
    return out, stacks


def _primary_depth(row: dict) -> Optional[int]:
    """The depth of the deepest frame holding the row's primary key."""
    for fd in reversed(row["stack"]):
        if fd["key"] == row["primary_key"]:
            return fd["depth"]
    return None


def _ops_text(ops: dict) -> str:
    return " · ".join(f"{k} {v}" for k, v in ops.items())


def render_text(doc: dict, top: int = 20) -> str:
    """The document for a reader: header, the ``top`` groups by size, then per instruction
    its address, SASS and stack ``file:line[k/N] › …`` with ``*`` on the primary frame."""
    what = "sub-expression" if doc["by"] == "part" else "source line"
    head = (f"SASS provenance of {doc['function']}: {doc['instructions']} "
            f"instructions, grouped by {what} (by {doc['by']})"
            + (", plain -lineinfo listing" if doc["plain"] else ""))
    if doc["key"] is not None:
        head += (f"; the rows of group {doc['key']}" if doc.get("opcodes")
                 else f"; the {len(doc['rows'])} of group {doc['key']}")
    window = doc.get("window")
    if window:
        head += f"; rows idx {window[0]}..{window[1] - 1}"
    kept = doc.get("filtered")
    if kept:
        by_what = " and ".join(f"{k} {kept[k]!r}" for k in ("match", "own") if k in kept)
        head += f"; {kept['kept']} of {kept['of']} rows kept by {by_what}"
    out = [head,
           f"[idx] is the instruction's 0-based index (the UI's # is idx + 1). "
           f"Stacks run outermost › innermost. file:line[k/N]: this "
           f"instruction is the k-th of the N whose stack holds that frame's "
           f"{what}; * marks the frame the instruction is attributed to; "
           f"(raw) marks a SASS-reported line no loaded source maps."]
    n = doc["tail_hidden"]
    if n:
        one = n == 1
        out.append(f"{n} dead instruction{'' if one else 's'} at the end "
                   f"{'is' if one else 'are'} left out, as in the SASS pane: "
                   f"the branch that jumps to itself and the NOP pad, which "
                   f"nothing reaches. --tail (tail: true) keeps "
                   f"{'it' if one else 'them'}.")
    groups = doc["groups"]
    shown = groups[:max(0, top)]
    out.append("")
    total = doc.get("groups_total")
    out.append(f"groups: {len(groups)}"
               + (f" of {total} (key {doc['key']})" if total is not None else "")
               + (f", the {len(shown)} largest:" if shown else ""))
    for g in shown:
        via = g["n"] - g["direct"]
        where = (g["key"][2:] + "(raw)" if g["key"].startswith("r:")
                 else f"{_js_str(g['file'])}:{_js_str(g['line'])}")
        snippet = g["subexpr"] if g["subexpr"] is not None else g["text"]
        out.append(f"  {g['n']:>6}  {g['key']}  {where}  "
                   f"direct {g['direct']}, via inlining {via}"
                   + (f"  | {_clip(snippet)}" if snippet else ""))
        if g.get("spans") is not None:
            out.append("          idx " + ",".join(f"{a}..{b - 1}" if b - a > 1 else str(a)
                                                   for a, b in g["spans"]))
        if g.get("opcodes") is not None:
            out.append("          own rows: " + _ops_text(g["opcodes"]))
    out.append("")
    if doc.get("opcodes"):
        if doc.get("no_lineinfo"):
            out.append("rows with no lineinfo: " + _ops_text(doc["no_lineinfo"]))
        if doc["truncated"]:
            out.append(f"(the index stopped at CAP = {CAP} entries: "
                       f"{doc['instructions'] - doc['indexed']} later instructions are in "
                       f"no group; unindexed: " + _ops_text(doc.get("unindexed") or {}) + ")")
        out.append("own rows: each row counted once, by mnemonic, under the group of the "
                   "line or sub-expression it is attributed to; a group that owns none is "
                   "not listed")
        return "\n".join(out) + "\n"
    if doc.get("groups_only"):
        out.append("groups only: {key: <a group key>} lists that group's instructions, "
                   "{rows: [lo, hi]} a window of them (idx, hi exclusive)")
        return "\n".join(out) + "\n"
    out.append("instructions:")
    for r in doc["rows"]:
        n = r.get("idx")
        out.append(f"  [{n if n is not None else '?'}] {r['addr'] or '?'}  {r['sass'] or ''}")
        stack = r["stack"]
        if not stack:
            out.append("      (no lineinfo)")
            continue
        star = _primary_depth(r)
        out.append("      " + " › ".join(
            f"{_where(fd)}[{fd['rank']}/{fd['of']}]"
            + ("*" if fd["depth"] == star else "") for fd in stack))
        own = stack[star if star is not None else -1]
        if own["subexpr"] is not None:
            out.append(f"      = {_clip(own['subexpr'], 100)}")
        elif own["text"]:
            out.append(f"      | {_clip(own['text'], 100)}")
    if doc["truncated"]:
        out.append("")
        out.append(f"(the index stopped at CAP = {CAP} entries, one per "
                   f"instruction and distinct key of its stack: "
                   f"{doc['instructions'] - doc['indexed']} later "
                   f"instructions are not indexed)")
    return "\n".join(out) + "\n"

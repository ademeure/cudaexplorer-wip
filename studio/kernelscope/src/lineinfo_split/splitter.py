"""Split CUDA/C++ compute expressions into one sub-expression per source line, for precise lineinfo.

Association, scalar types, lvalue contexts and conditional effects are preserved; unknown AST
forms stay verbatim. Offsets are bytes until UI conversion. The work lives in split_nodes
(cursor predicates, data model), split_xform (the Splitter), split_collect (target discovery)
and split_emit (splicing); this module runs whole splits and re-exports what callers use."""
from __future__ import annotations

import bisect
import collections
import contextlib
import ctypes
import functools
import hashlib
import os
import re
import stat as _stat
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import clang.cindex as C
from rsi_core import forksafe

from . import clang_setup, parse_inputs, source_text, stages
from .clang_setup import fast_children, get_index  # noqa: F401
from .split_collect import (  # noqa: F401
    _PP_CURSOR_KINDS, _drop_top_children, _enter_inline_helper, _file_buffer, _helper_probe,
    _helper_unnamed, _identifier_use_offsets, _include_graph, _includers_of_our_files,
    _is_constexpr_fn, is_device_fn, is_global_fn, _jump_bypass_positions,
    _launch_macro_matcher, _launch_macro_names, _launch_tokens_in, _macro_constexpr_probe,
    _macro_use_ranges, marked_inline_helper, _multiply_included, _parse_args, _pick_prefix,
    _pp_scan, _project_diagnostics, _subtree_is_foreign, _tu_top_children, _walk_collect,
    walk_in_files, _HASH, _PP_GAP, _SPLICES, _unspliced, NeedFullIndex)
from .split_emit import (  # noqa: F401
    _ASSERT_CALL_RE, _apply_xforms, _splice_file, _xf_config_key,
    harvest_xf_reuse, has_line_directive, is_line_sensitive, line_sensitive_files,
    logical_line_numbers, seed_xf_cache)
from .split_nodes import (  # noqa: F401
    _BUILTIN_VAR_READ, FUNC_KINDS, Part, _children, _collect_escaped_locals,
    _crosses_directive, _Emit, _realpath_cached, _StmtXform, safe_kind, watched_types)
from .split_xform import Splitter  # noqa: F401


@dataclass
class SplitResult:
    source_path: str
    output_path: Optional[str]
    output_src: str
    parts: List[Part]
    stmts_transformed: int
    stmts_skipped: int
    notes: List[str] = field(default_factory=list)
    num_targets: int = 0
    stmts_tracked: int = 0  # statements left verbatim but given a tracking Part
    parse_mode: str = "shim"  # 'cuda' or 'shim'
    # line_map[p-1] = original line of output line p; None for a verbatim mirror.
    line_map: Optional[List[int]] = None
    # disable_keys: how many asked statements were kept whole, and the keys no statement
    # matched. A non-empty unmatched list means none were applied. None = none asked.
    disable_keys_applied: int = 0
    disable_keys_unmatched: Optional[List[Tuple[int, int, int]]] = None
    # splice_src: the [start, end) of each statement left as written because it reaches into a held range,
    # and of each kept whole because joining its lines would move a line it may read
    held_unsplit: List[Tuple[int, int]] = field(default_factory=list)
    kept_whole: List[Tuple[int, int]] = field(default_factory=list)

    def map_dict(self) -> dict:
        return {
            "schema": "lineinfo-split/map@1",
            "source_file": os.path.abspath(self.source_path),
            "output_file": os.path.abspath(self.output_path) if self.output_path else None,
            **_map_tail(self), "line_map": self.line_map,
        }


def _map_tail(r) -> dict:
    """The keys a file map and a tree map share, in wire order."""
    return {"generated_unix": int(time.time()), "stmts_transformed": r.stmts_transformed,
            "stmts_skipped": r.stmts_skipped, "stmts_tracked": r.stmts_tracked,
            "parse_mode": r.parse_mode, "notes": r.notes, "parts": [p.to_dict() for p in r.parts]}


@dataclass
class TreeFile:
    """One project file emitted by ``split_tree``."""
    path: str            # project-relative path (POSIX separators)
    abs_path: str        # original absolute path
    orig_src: str
    output_src: str      # == orig_src when nothing was split
    stmts_transformed: int = 0
    stmts_tracked: int = 0
    stmts_skipped: int = 0
    line_map: Optional[List[int]] = None   # None = verbatim mirror


@dataclass
class TreeSplitResult:
    main_path: str
    project_root: str
    shadow_dir: Optional[str]
    files: List[TreeFile]
    parts: List[Part]                 # in files[] order
    stmts_transformed: int
    stmts_skipped: int
    notes: List[str] = field(default_factory=list)
    num_targets: int = 0
    stmts_tracked: int = 0
    parse_mode: str = "shim"
    # project-relative file owning each global target; verify's salvage groups by it
    targets_file: List[str] = field(default_factory=list)
    # every kept-whole decision, so traces replay the same transform
    reverted: List[dict] = field(default_factory=list)
    # sha256 of the bytes those offsets index, per file in ``reverted``
    reverted_sha256: Dict[str, str] = field(default_factory=dict)
    # global target -> the rewrite classes of its transform (split_emit.classify_xform), for
    # every target this emit transformed; a target kept whole here keeps the classes an earlier
    # emit of the same prep found (TreeSplitPrep.target_classes)
    target_classes: Dict[int, Tuple[str, ...]] = field(default_factory=dict)

    @property
    def output_src(self) -> str:
        return self.files[0].output_src

    def map_dict(self) -> dict:
        return {
            "schema": "lineinfo-split/treemap@1",
            "main_file": os.path.abspath(self.main_path),
            "project_root": self.project_root,
            "shadow_dir": self.shadow_dir,
            "files": [{"path": f.path, "abs_path": f.abs_path,
                       "stmts_transformed": f.stmts_transformed,
                       "stmts_tracked": f.stmts_tracked,
                       "stmts_skipped": f.stmts_skipped,
                       "line_map": f.line_map} for f in self.files],
            **_map_tail(self),
        }


@functools.lru_cache(maxsize=1)
def transform_fingerprint() -> str:
    """Content hash of the splitter modules, splitter.py and every split_*.py (a cache key
    for remembered verdicts). The file list is derived, so a new split module counts."""
    h = hashlib.sha256()
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        names = sorted(n for n in os.listdir(here)
                       if n == "splitter.py" or (n.startswith("split_") and n.endswith(".py")))
        for name in names:
            with open(os.path.join(here, name), "rb") as fh:
                h.update(fh.read())
    except OSError:
        return "nofile"   # zipped/frozen install
    return h.hexdigest()[:12]


# Readers refuse every unknown version of the split_reverted replay record.
SPLIT_REVERTED_VERSION = 1


def split_reverted_record(reverted, sha256=None) -> dict:
    """The artifact's ``split_reverted`` value for an emit's reverted statements."""
    return {"version": SPLIT_REVERTED_VERSION,
            "files": dict(sha256 or {}),
            "statements": [dict(r) for r in reverted]}


def statement_keys(nodes) -> List[Tuple[int, int, int]]:
    """Position-free identity of each target: ``(start byte, end byte, occurrence)`` of its
    extent, occurrence ranking targets sharing one extent (a macro expanding to two
    statements). Carries a disable decision to another parse of the same bytes (the trace's
    instrument split), where an unmatched key is detectable."""
    seen: Dict[Tuple[int, int], int] = collections.Counter()
    out: List[Tuple[int, int, int]] = []
    for n in nodes:
        k = (n.extent.start.offset, n.extent.end.offset)
        out.append((*k, seen[k]))
        seen[k] += 1
    return out


def _merged(ranges) -> List[Tuple[int, int]]:
    """``[start, end)`` ranges as sorted, disjoint ones (overlapping or touching ranges joined)."""
    out: List[Tuple[int, int]] = []
    for a, b in sorted((int(a), int(b)) for a, b in ranges if b > a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def split_source(path: str, output_path: Optional[str] = None, arch: int = 890,
                 extra_includes: Optional[List[str]] = None,
                 src_override: Optional[str] = None,
                 comments: bool = True, disable=None,
                 instrument: bool = False,
                 instrument_keep: Optional[str] = None,
                 parse_mode: str = "auto",
                 split_store_index: bool = True,
                 split_builtin_reads: bool = False,
                 split_inline_helpers: bool = False,
                 disable_keys=None,
                 defines: Optional[List[str]] = None,
                 held=None, splice_src: Optional[bytes] = None,
                 probe_fn: str = "__lis_probe", first_id: int = 0,
                 source_label: Optional[str] = None,
                 project_dir: Optional[str] = None) -> SplitResult:
    """Split one CUDA/C++ source, optionally writing the output. Disable keys apply only
    when every one matches; parse mode and defines must describe what the caller compiles.
    A source that is not UTF-8 raises :class:`source_text.SourceNotUtf8` naming it
    ``source_label`` (else ``path``) before the parse, so no caller writes or compiles its
    text with a byte replaced. So does a project header it includes, one under its
    directory, or under ``project_dir`` when ``path`` is a copy parsed elsewhere (a block trace's
    parse dir), after the parse (_refuse_headers_not_utf8). A header from anywhere else, such as an
    ``extra_includes`` library outside that directory, is not the person's to save again: it
    compiles with its own bytes, as nvcc reads it. So does one found only through an
    ``extra_includes`` directory inside the project, such as a vendored ``third_party/lib``.

    ``splice_src`` (a block trace's twins, inline_sass/blocktrace.py): the text the output is
    made from, which is the parsed source but for the ``held`` ``[start, end)`` ranges. No
    statement transform touches a held range, every line keeps its number, a kernel other than
    ``instrument_keep`` is held rather than blanked, no ``#include`` is added, and the probes are
    spelt ``probe_fn`` with ids from ``first_id``."""
    if src_override is not None:
        src = src_override.encode("utf-8") if isinstance(src_override, str) else src_override
    else:
        with open(path, "rb") as f:
            src = f.read()
    source_text.utf8_text(src, source_label or path)
    held = _merged(held or ())
    if splice_src is not None:
        splice_src = bytes(splice_src)
        # the output is made from it, and a held range holds text the parse never saw
        source_text.utf8_text(splice_src, source_label or path)
        cuts = [0] + [x for r in held for x in r] + [len(src)]
        if len(splice_src) != len(src) or any(
                splice_src[a:b] != src[a:b] for a, b in zip(cuts[::2], cuts[1::2])):
            raise ValueError("splice_src differs from the parsed source outside the held ranges")
    mode, args = _parse_args(arch, extra_includes, defines, parse_mode)

    def collect(index):
        tu, stand_ins = clang_setup.parse_with_missing_header_stand_ins(
            index, path, args, [(path, src)],
            C.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)
        try:
            abspath = os.path.realpath(path)
            if clang_setup.index_is_local(index):
                _require_local_walk(tu, stand_ins, abspath.__eq__)
            rp_cache: dict = {}
            _refuse_headers_not_utf8(tu, abspath, src, rp_cache, extra_includes or (), project_dir)
            # built on the first macro-broken extent, then cached on the Splitter
            macro_uses = functools.partial(_macro_use_ranges, tu, abspath, rp_cache, src)

            def same_file(f) -> bool:
                try:
                    return f is not None and _realpath_cached(f.name, rp_cache) == abspath
                except Exception:
                    return False
            errors, notes = _parse_notes(tu, stand_ins, {abspath: src},
                                         lambda file: abspath if same_file(file) else None, tree=False)
            err_offsets = errors[abspath]
            walk = _SourceWalk(src, _macro_constexpr_probe(tu, abspath, rp_cache, src), rp_cache,
                               split_inline_helpers, instrument_keep if instrument else None, notes,
                               err_offsets)
            # only this file's top-level subtrees can hold its functions (a cuda-parse preorder is
            # ~175k cursors, nearly all toolkit headers)
            for cur in walk_in_files(tu, abspath.__eq__, rp_cache):
                if (safe_kind(cur) in FUNC_KINDS and cur.is_definition()
                        and same_file(cur.location.file) and is_device_fn(cur)):
                    walk.function(cur)
            return tu, walk, macro_uses, notes, err_offsets
        except BaseException:
            clang_setup.drop_tu_caches(tu)
            raise

    # A one-file trace only walks this file. Use the tree split's local index
    # when it accounts for every declaration that the full walk could visit.
    if instrument and _LIGHT_SPLIT and clang_setup.pch_enabled(args):
        try:
            result = collect(clang_setup.get_local_index())
        except NeedFullIndex:
            result = collect(get_index())
    else:
        result = collect(get_index())
    tu, walk, macro_uses, notes, err_offsets = result
    try:
        targets, jump_guard = walk.targets, walk.jump_guard
        prefix = _pick_prefix(src.decode("utf-8", "replace"))
        # A held range is text the parse never saw, so a local may escape there (a block that takes
        # its address): with no escape facts every read-order hoist stays, which keeps evaluation
        # order as written.
        escaped = None if splice_src is not None else walk.escaped
        if walk.helpers:
            uses = _identifier_use_offsets(tu, walk.helper_file, src)
            _decide_helpers(walk.helpers, uses, jump_guard, notes, lambda _h, elig: _helper_probe(
                src, path, prefix, elig, split_store_index, split_builtin_reads,
                escaped, macro_uses))
        sp = Splitter(src, path, prefix=prefix,
                      split_store_index=split_store_index,
                      split_builtin_reads=split_builtin_reads,
                      escaped_locals=escaped,
                      macro_uses=macro_uses,
                      lay_out_asm=splice_src is None and not is_line_sensitive(src))
        sp.notes = notes
        keyed: set = set()
        unmatched: Optional[List[Tuple[int, int, int]]] = None
        if disable_keys is not None:
            index_of = {k: i for i, k in enumerate(statement_keys(n for _t, n in targets))}
            asked = [tuple(k) for k in disable_keys]
            unmatched = [k for k in asked if k not in index_of]
            if not unmatched:
                keyed = {index_of[k] for k in asked}
        dead_ranges = walk.dead_ranges
        kept_whole: List[Tuple[int, int]] = []
        if splice_src is not None:
            # The twins keep every function's text, so another kernel's blocks number in source
            # order, and probe only the traced kernel's own body: a helper an else body calls fires
            # a different number of times in each twin, and its call's value is recorded where the
            # kernel calls it.
            held = _merged(held + walk.other_bodies)
            dead_ranges = None
        # the verifier's disabled statements, which the splice keeps on their lines; a jump-guarded
        # one is only kept from hoisting, and a line break moves no code across a jump
        disabled = frozenset(set(disable or ()) | keyed)
        xforms, transformed, tracked, skipped = _apply_xforms(
            sp, [(i, t, n) for i, (t, n) in enumerate(targets)], disabled | jump_guard, err_offsets,
            held=held)
        prune = walk.keep_seen and not walk.dp_launch
        if prune and dead_ranges:
            sp.notes.append(
                f"instrument: {len(dead_ranges)} non-traced kernel bodies "
                f"emitted blank — the cubin carries only '{instrument_keep}'")
        elif walk.dp_launch and dead_ranges:
            sp.notes.append(
                "instrument: device-side kernel launch (<<<) detected — "
                "non-traced kernels NOT pruned (a pruned child could be "
                "launched at runtime)")
        output_bytes, parts, _, line_map = _splice_file(
            src if splice_src is None else splice_src, xforms, comments, instrument, first_id,
            os.path.basename(path), sp.prefix, dead_ranges=(dead_ranges if prune else None),
            keep_lines=splice_src is not None, probe_fn=probe_fn, kept_whole=kept_whole,
            macro_uses=macro_uses if splice_src is not None else None, disabled=disabled)
        output_src = output_bytes.decode("utf-8")       # UTF-8 in (checked above), ASCII added
        if instrument and splice_src is None:
            output_src = '#include "lis_probe.cuh"\n' + output_src
            line_map = [1] + line_map          # the prepended include line
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(output_bytes)
        return SplitResult(
            source_path=path, output_path=output_path, output_src=output_src,
            parts=parts, stmts_transformed=transformed, stmts_skipped=skipped,
            notes=sp.notes, num_targets=len(targets), stmts_tracked=tracked,
            parse_mode=mode, line_map=line_map,
            disable_keys_applied=len(keyed), disable_keys_unmatched=unmatched,
            held_unsplit=list(getattr(sp, "held_unsplit", ())), kept_whole=kept_whole,
        )
    finally:
        # the walk's cursor memos hold the unit in a cycle only a gc pass would free
        clang_setup.drop_tu_caches(tu)


def _require_local_walk(tu, stand_ins, in_scope):
    """Retry with the full index if the walk needs the toolkit's declarations."""
    if clang_setup.tu_pch_unread(tu):
        # another process replaced or pruned the PCH under this build; the next build finds it
        # steady again and its own light unit reads the facts
        raise NeedFullIndex("the toolkit PCH changed under the parse", this_build=True)
    facts = clang_setup.tu_pch_facts(tu)
    if facts is not None and (facts.decls_without_file
                              or any(in_scope(p) for p in facts.files)):
        raise NeedFullIndex("the toolkit PCH's own cursors would be walked")
    # A fatal error silences every diagnostic after it. A full unit that meets one in its
    # preamble still reports the main file's later errors, so the two units' diagnostics
    # (and so the missing headers the stand-ins answer) can differ.
    if stand_ins or any(d.severity >= C.Diagnostic.Fatal for d in tu.diagnostics):
        raise NeedFullIndex("a fatal error or a missing header in the parse")


def _refuse_headers_not_utf8(tu, main_abs: str, main_src: bytes, rp_cache: dict, search_dirs,
                             project_dir: Optional[str] = None) -> None:
    """Raise source_text.SourceNotUtf8 for the first header ``tu`` includes from under the person's
    directory, ``project_dir`` or else the main file's (the project, as far as one file's split can
    tell it), that is not UTF-8. The split rewrites only the main file, but its callers compile the
    headers beside it, so such a header is refused by name as prepare_tree_split refuses a file under
    its project root. It is named relative to that directory. A header outside it, the
    toolkit's or a library's on an ``-I``, is never refused: it compiles with its own bytes, and a
    page that shows it decodes it for display only (library_sources.read). Nor is one found only
    through an ``-I`` among ``search_dirs`` into a subdirectory of the project, such as a vendored
    ``third_party/lib`` (source_text.refuse_files_under says how an inclusion is told apart).
    ``main_src`` is the main file's text as parsed, which may live only in memory. A block trace
    checks the headers each of its twins' compiles read the same way (blocktrace._headers_read_refusal)."""
    from .include_origin import Inclusion, name_at_offset
    here = os.path.realpath(project_dir) if project_dir else os.path.dirname(main_abs)
    prefix = here.rstrip(os.sep) + os.sep
    texts = {main_abs: main_src}

    def inclusion(name: str, includer, offset) -> Inclusion:
        """The inclusion of ``name``, its directive read at libclang's byte ``offset`` (in the file, as
        it is on disk, so a #line directive moves nothing) of ``includer``."""
        if isinstance(includer, BaseException) or includer is None:
            return Inclusion(name, None)
        real = _realpath_cached(str(includer), rp_cache)
        if real not in texts:
            try:
                with open(real, "rb") as f:
                    texts[real] = f.read()
            except OSError:
                texts[real] = b""
        spelt, quoted = (None, None) if offset is None else name_at_offset(texts[real], offset)
        return Inclusion(name, str(includer), spelt, quoted)
    source_text.refuse_files_under(
        here, (inclusion(str(name), includer, offset)
               for name, includer, offset in clang_setup.tu_includes_at(tu)
               if not isinstance(name, BaseException)
               and _realpath_cached(str(name), rp_cache).startswith(prefix)),
        search_dirs=list(search_dirs), skip=(main_abs,))


def _parse_notes(tu, stand_ins, sources: dict, resolve_file, tree: bool):
    """-> (parse errors by project file, notes): the stand-in headers, then the diagnostics
    in words. The split parser's own errors leave statements unsplit, never the build."""
    errors, sys_errs, launch_errs = _project_diagnostics(tu, sources, resolve_file)
    notes = [clang_setup.missing_header_note(stand_ins)] if stand_ins else []
    n_err = sum(len(v) for v in errors.values())
    if n_err:
        where = "project sources" if tree else "source"
        notes.append(f"{n_err} parse error(s) in {where} (the "
                     "split parser's, not nvcc's: the build is unaffected); affected "
                     "statements left unsplit (tracked verbatim where the "
                     "statement extent is sane)")
    if launch_errs:
        notes.append(f"{launch_errs} kernel-launch (<<<...>>>) diagnostics "
                     "(expected without the toolkit's launch API; launches are "
                     "host statements, never split targets)")
    if sys_errs:
        notes.append(f"{sys_errs} parse error(s) outside the project "
                     "(ignored; do not affect project code)" if tree else
                     f"{sys_errs} parse error(s) in system headers (ignored; do not "
                     "affect kernel code)")
    return errors, notes


@dataclass
class _FunctionTargets:
    """One device function's split targets: (tag, statement) in walk order, the positions a
    goto or switch jump forces verbatim, and whether it is a marked-inline helper (decided
    after the walk, by _decide_helpers)."""
    targets: List[Tuple[str, "C.Cursor"]]
    guarded: set
    helper: bool


def _function_targets(cur, body, src: bytes, macro_cx, split_inline_helpers: bool,
                      notes: List[str], where: str, rec: Optional[dict] = None
                      ) -> Optional[_FunctionTargets]:
    """The targets of one function body, or None when it is kept whole (constexpr).
    ``where`` prefixes its notes (a tree split names the file). ``rec`` is the function's
    collect record (_CollectReuse.record): a settled one from the previous build answers the
    verdicts, an empty one is filled with them."""
    if rec is not None and "ft" in rec:
        got = _reused_targets(cur, body, src, notes, rec["ft"])
        if got is _STALE:
            raise _StaleRecord()
        return got
    n0 = len(notes)
    ft = _fresh_targets(cur, body, src, macro_cx, split_inline_helpers, notes, where)
    if rec is not None:
        rec["ft"] = ((True, False, frozenset(), (), tuple(notes[n0:])) if ft is None else
                     (False, ft.helper, frozenset(ft.guarded), tuple(t for t, _n in ft.targets),
                      tuple(notes[n0:])))
    return ft


_STALE = object()


class _StaleRecord(Exception):
    """A settled record that does not fit this build's statements: the collect starts over
    without reuse (prepare_tree_split), since the escapes it already took may be stale too."""


def _reused_targets(cur, body, src: bytes, notes: List[str], ft_rec):
    """A settled record's verdicts on this build's cursors: the statements are collected again
    (the emit needs this unit's cursors) and must carry the recorded tags, else _STALE."""
    constexpr, helper, guarded, tags, fnotes = ft_rec
    if constexpr:
        notes.extend(fnotes)
        return None
    ftargets: List[Tuple[str, "C.Cursor"]] = []
    _walk_collect(body, src, ftargets)
    if safe_kind(cur.result_type) in ("LVALUEREFERENCE", "RVALUEREFERENCE"):
        ftargets = [("return_ref" if t == "return" else t, n) for t, n in ftargets]
    if tuple(t for t, _n in ftargets) != tags:
        return _STALE
    notes.extend(fnotes)
    return _FunctionTargets(ftargets, set(guarded), helper)


def _fresh_targets(cur, body, src: bytes, macro_cx, split_inline_helpers: bool,
                   notes: List[str], where: str) -> Optional[_FunctionTargets]:
    if _is_constexpr_fn(cur, body, src, macro_cx):
        notes.append(
            f"{where}{cur.spelling}: constexpr/consteval function kept whole (a split "
            "body can no longer be called in a constant expression)")
        return None
    ftargets: List[Tuple[str, "C.Cursor"]] = []
    _walk_collect(body, src, ftargets)
    if safe_kind(cur.result_type) in ("LVALUEREFERENCE", "RVALUEREFERENCE"):
        # a value temp in a reference-returning function would dangle
        ftargets = [("return_ref" if t == "return" else t, n) for t, n in ftargets]
    helper = bool(not split_inline_helpers and ftargets
                  and marked_inline_helper(cur, body, src))
    guarded = _jump_bypass_positions(body, ftargets)
    if guarded:
        notes.append(
            f"{where}{cur.spelling or '<fn>'}: {len(guarded)} statement(s) "
            "tracked verbatim (a goto/switch jump would bypass the "
            "initialization of hoisted temps — ill-formed C++)")
    return _FunctionTargets(ftargets, guarded, helper)


@dataclass
class _Helper:
    """A marked-inline device helper waiting for its decision: ``key`` is how the use table
    names its declaration, ``fp`` its file (a tree split's), ``indices`` its targets'
    indices, ``errs`` its file's parse errors."""
    where: str
    name: str
    key: object
    fp: Optional[str]
    indices: List[int]
    targets: List[Tuple[str, "C.Cursor"]]
    errs: list
    rkey: object = None             # its function's collect record key (a tree split's)


def _decide_helpers(helpers: List[_Helper], uses: dict, jump_guard: set, notes: List[str],
                    probe) -> None:
    """Enter each helper (split through its call site) or keep it whole (its targets join
    ``jump_guard``). Decided after the walk: a caller may be defined after the callee, and
    a header helper's only call site is usually in a file not reached yet. ``probe(helper,
    elig)`` measures what splitting ``elig`` would emit."""
    # A shared header's helpers that nothing names (most of a lessons.cuh) get one note per
    # file, not one each: they would bury the notes about the code that runs.
    unnamed: Dict[str, List[str]] = {}
    for h in helpers:
        # Only targets the real emission would hoist may vote: not jump-guarded, not
        # overlapping a parse error; else the note claims a split that stays verbatim.
        elig = [t for g, t in zip(h.indices, h.targets)
                if g not in jump_guard
                and not any(t[1].extent.start.offset <= eo <= t[1].extent.end.offset
                            for eo, _ in h.errs)]
        if _helper_unnamed(h.name, h.key, uses):
            jump_guard |= set(h.indices)
            unnamed.setdefault(h.where, []).append(h.name)
            continue
        enter, why = _enter_inline_helper(h.name, h.key, uses, lambda h=h, e=elig: probe(h, e))
        if enter:
            # len(elig): a jump-guarded statement of an entered helper stays verbatim
            notes.append(
                f"{h.where}{h.name}: {len(elig)} of {len(h.indices)} statement(s) SPLIT "
                f"through the call site (inline device helper, entered because {why})")
            continue
        jump_guard |= set(h.indices)
        notes.append(
            f"{h.where}{h.name}: {len(h.indices)} statement(s) tracked verbatim (inline "
            f"device helper kept whole because {why}; its SASS attributes through the -gi "
            "inline chain; split_inline_helpers=True restores sub-expression splitting)")
    for where, names in unnamed.items():
        names = list(dict.fromkeys(names))
        shown = ", ".join(names[:24]) + (f", +{len(names) - 24} more" if len(names) > 24 else "")
        one = len(names) == 1
        notes.append(
            f"{where}{len(names)} inline device helper{'' if one else 's'} that nothing in "
            f"this project's device code names, so the compiler never emits "
            f"{'it' if one else 'them'}; kept whole: {shown}")


class _Walk:
    """What both walks share: targets numbered in walk order (the disable set's index space),
    the jump-guarded ones, the escape union (None once one body fails analysis, which
    disables order narrowing everywhere) and the marked-inline helpers."""

    def __init__(self, rp_cache: dict, split_inline_helpers: bool, notes: List[str]):
        self.rp_cache = rp_cache
        self.split_inline_helpers = split_inline_helpers
        self.notes = notes
        self.n = 0
        self.jump_guard: set = set()
        self.escaped: Optional[set] = set()
        self.helpers: List[_Helper] = []
        self._seen = set()

    def _body(self, key, cur, src: bytes, rec: Optional[dict] = None):
        """``cur``'s body, or None without one or when seen before; any body joins the
        escape union (``rec``: the function's collect record, as in _function_targets)."""
        dup = key in self._seen
        self._seen.add(key)
        body = next((c for c in _children(cur) if safe_kind(c) == "COMPOUND_STMT"), None)
        if body is not None and self.escaped is not None:
            if rec is not None and "esc" in rec:
                esc = rec["esc"]
            else:
                with watched_types() as fragile:
                    esc = _collect_escaped_locals(body, src, self.rp_cache)
                if rec is not None:
                    rec["esc"] = None if esc is None else frozenset(esc)
                    if fragile:
                        rec["fragile"] = True
            self.escaped = None if esc is None else (self.escaped | esc)
        return None if dup else body

    def _number(self, ft: _FunctionTargets, where: str, cur, key, fp, errs,
                rkey=None) -> range:
        """Number one function's targets; a helper waits for _decide_helpers."""
        g0 = self.n
        self.n += len(ft.targets)
        self.jump_guard |= {g0 + p for p in ft.guarded}
        if ft.helper:
            self.helpers.append(_Helper(where, cur.spelling or "<fn>", key, fp,
                                        list(range(g0, self.n)), ft.targets, errs, rkey))
        return range(g0, self.n)


class _SourceWalk(_Walk):
    """split_source's walk over one file's device functions. With ``instrument_keep``, the
    other __global__ bodies are emitted blank (structure and parts kept) so the instrumented
    cubin carries only the traced kernel; only when that kernel is seen, and never with a
    device-side launch (a pruned sibling could be launched)."""

    def __init__(self, src: bytes, macro_cx, rp_cache: dict, split_inline_helpers: bool,
                 instrument_keep: Optional[str], notes: List[str], err_offsets: list):
        super().__init__(rp_cache, split_inline_helpers, notes)
        self.src = src
        self.err_offsets = err_offsets
        self.macro_cx = macro_cx
        self.instrument_keep = instrument_keep
        # this file's macros that can start a kernel, read only for an instrument_keep split
        self.launch_macro = (_launch_macro_matcher(_launch_macro_names([src]))
                             if instrument_keep is not None else None)
        self.targets: List[Tuple[str, "C.Cursor"]] = []
        self.helper_file = None              # the first helper's clang File: the use scan's
        self.dead_ranges: List[Tuple[int, int]] = []
        # every function body but the kept kernel's, whole: a block trace's twins probe that body alone
        self.other_bodies: List[Tuple[int, int]] = []
        self.keep_seen = False
        self.dp_launch = False

    def function(self, cur) -> None:
        body = self._body((cur.extent.start.offset, cur.extent.end.offset), cur, self.src)
        if body is None:
            return
        if self.instrument_keep is not None:
            self._instrument_prune(cur, body)
            if not (is_global_fn(cur) and cur.spelling == self.instrument_keep):
                self.other_bodies.append((body.extent.start.offset, body.extent.end.offset))
        ft = _function_targets(cur, body, self.src, self.macro_cx, self.split_inline_helpers,
                               self.notes, "")
        if ft is None:
            return
        if ft.helper and not self.helpers:
            # cur.location.file, not extent.start.file, matches the offsets the use scan
            # compares (they differ for a macro-spliced declaration)
            self.helper_file = cur.location.file
        self.targets += ft.targets
        self._number(ft, "", cur, cur.location.offset, None, self.err_offsets)

    def _instrument_prune(self, cur, body) -> None:
        # dynamic parallelism: a device body that launches (`<<<`, a launch API, or a macro
        # around either) may reach a pruned sibling at runtime, so no pruning at all
        span = self.src[body.extent.start.offset: body.extent.end.offset]
        if _launch_tokens_in(span) or (self.launch_macro is not None
                                       and self.launch_macro.search(span)):
            self.dp_launch = True
        if is_global_fn(cur):
            if cur.spelling == self.instrument_keep:
                self.keep_seen = True
            else:
                ia = body.extent.start.offset + 1  # keep braces
                self.dead_ranges.append((ia, max(ia, body.extent.end.offset - 1)))


# What a function's AST may hold that differs between two parses of the same bytes: a clock
# macro's value, and what a probe of the file system or an #embed finds, which no recorded file
# state covers (_volatile_text).
_CLOCK_MACROS = (b"__TIME__", b"__DATE__", b"__TIMESTAMP__")
_PROBES = (b"__has_include", b"__has_embed")


def _volatile_text(buf: bytes, probes: bool = True) -> bool:
    """Does ``buf`` name a clock macro, or (``probes``) a file-system probe or an #embed? A
    spelling counts across line splices, as clang joins it; one assembled by token pasting is
    not seen (the documented gap)."""
    flat = _unspliced(buf)
    if any(m in flat for m in _CLOCK_MACROS):
        return True
    return probes and (any(m in flat for m in _PROBES)
                       or _EMBED_DIRECTIVE.search(buf) is not None)
# Off: every build derives every collect record afresh (_CollectReuse); the tests' reference.
_COLLECT_REUSE = True


def _common_prefix(a: bytes, b: bytes) -> int:
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class _CollectReuse:
    """The collect records a tree split may take from the previous build of the same cached
    translation unit (clang_setup.tu_store), so that a scoped edit re-derives only what the
    edit can reach.

    Reuse needs the two units to differ only in the main file's bytes from Φ, the first byte that
    changed: the same arguments (the store belongs to one parse-cache entry); every file the unit
    included the same (a project file's bytes, another's size, modification and change times and
    inode) and unchanged while either build parsed; no clock macro anywhere, and no __has_include,
    __has_embed or #embed in the arguments or in any file outside /usr and the venv (two parses
    of the same bytes could differ); the main file never included; and no #include line of the
    main file reaching Φ in either unit, so that every header is entered before Φ. Then clang, which parses in one pass, has seen the same tokens up to Φ in both
    units, and a function whose top-level declaration the parser finished before Φ has the same
    AST and macro expansions. Such a function is settled when its top-level declaration and the
    function itself end in a header, or before Φ in the main file at a plain file location (a
    macro argument's end reads as the macro's start). Its escaped locals, constexpr and
    inline-helper verdicts, jump guards, notes and inline-helper probe are then the previous
    build's.

    What clang adds after Φ must not change those answers either. They read the function's own
    AST and the types it names, and libclang answers for the finished unit. So an answer that
    read a record type whose completeness can still change (not defined, or a template
    specialization or a member of one, which a later use instantiates) is never reused
    (split_nodes.watched_types), and no record definition at or after Φ in the main file may
    complete a type declared before it, in either unit (one found during the walk starts the
    collect over without reuse). Every function's record is written each build and only the
    previous build's are read, and each occurrence of a function body (a header entered twice)
    has its own; only a first occurrence is reused. The statements themselves are collected
    afresh (the emit needs this unit's cursors) and must carry the recorded tags, else the collect
    starts over without reuse.

    Known gaps. The volatile checks read spellings (joined across line splices), so a __TIME__ or
    a __has_include assembled by token pasting (CAT(__TI, ME__)) goes unseen, and a split that
    depends on its value can reuse one second's answer in the next. And /usr and the venv are
    taken as fixed while a unit stays cached, as the parse cache takes them (it hashes none of
    their files and fingerprints none of their names): their headers do use __has_include, so a
    header installed there between two builds, where such a probe would find it, goes unseen.
    Last, the trust check sees a file, or a link on its path, that changed while clang parsed,
    but not a directory renamed away and back meanwhile (no file or link on the path changes).
    That build alone can then reuse records clang's reading of the other directory would not
    give; the next build's preamble check sees the other file's size and time and parses
    again."""

    def __init__(self, tu, main_abs: str, main_src: bytes, cfg: tuple, rp_cache: dict,
                 srcs: dict, pre: dict, parse_ns: int, volatile: bool = False):
        self.tu, self.main, self.src, self.cfg, self.rp_cache = (tu, main_abs, main_src, cfg,
                                                                 rp_cache)
        self.pre = pre                       # _pre_parse_sigs: the files just before the parse
        self.parse_ns = parse_ns             # time.time_ns() just before them
        self.store = clang_setup.tu_store(tu)
        # this build's number in the store, and the previous build's whose records it reuses:
        # the transform bank (split_emit) seeds only from the build the settled records match
        self.build: Optional[int] = None
        self.prev_build: Optional[int] = None
        if self.store is not None:
            self.build = self.store["builds"] = self.store.get("builds", 0) + 1
        self.phi = -1                    # no reuse
        self.old_records: dict = {}
        self.old_probes: dict = {}
        self.records: dict = {}          # this build's, for the next one
        self.probes: dict = {}
        self.settled: set = set()        # record keys answered from the previous build
        self._occurrences: dict = {}
        self._top = None
        self._top_settled: Optional[bool] = None
        self.late = -1                   # end of the last completing definition in main
        self.inc_end = _include_end(main_src)
        self.files, self.trusted = (self._file_state(srcs) if self.store is not None
                                    else (None, False))
        prev = self.store.get("collect") if self.store is not None else None
        if (prev is not None and prev["cfg"] == cfg and not volatile and self.files is not None
                and prev["trusted"] and self.trusted and prev["files"] == self.files):
            old = prev["main"]
            phi = len(main_src) + 1 if old == main_src else _common_prefix(old, main_src)
            if max(prev["inc_end"], prev["late"], self.inc_end) < phi:
                self.phi = phi
                self.prev_build = prev.get("build")
                self.old_records, self.old_probes = prev["records"], prev["probes"]

    def _file_state(self, srcs: dict) -> Tuple[Optional[dict], bool]:
        """``(state, trusted)`` of every file the unit included: a project file's bytes, another's
        size, modification and change times and inode. The state is None when a name is
        unreadable, the main file is among them, or another file names a clock macro, or, outside
        /usr and the venv, a __has_include or an #embed (_volatile_text: two parses of the same
        bytes could differ; the store, and for a root-only header in /usr or the venv
        _SHARED_STEADY too, remembers which file versions do not; prepare_tree_split looks in the project files). It is trusted when every file stood as it does now just
        before the parse (``pre``), or was last changed well before the parse began, and every
        symbolic link on the path clang named it by too: a file written during the build may have
        reached clang with other bytes, so neither this build nor a later one may reuse across
        this state, and only a trusted version is remembered as steady."""
        names: dict = {}                     # realpath -> every name clang opened it by
        try:
            for name, _src, _off in clang_setup.tu_includes_at(self.tu):
                name = clang_setup.tu_include_name(name)
                names.setdefault(_realpath_cached(name, self.rp_cache), {})[name] = None
            # and every file an inclusion directive names, its skipped inclusions included
            for name in _pp_scan(self.tu)[1]:
                if name is None:
                    return None, False
                names.setdefault(_realpath_cached(name, self.rp_cache), {})[name] = None
        except Exception:
            return None, False
        if self.main in names:
            return None, False               # a header could process the bytes past the edit
        steady = self.store.setdefault("steady", {})   # realpath -> a version found steady
        state: dict = {}
        trusted = True
        before = self.parse_ns - _WRITE_MARGIN_NS
        walked: dict = {}                    # _links_settled's paths resolved this build
        for rp, spellings in names.items():
            sig = _file_sig(rp)
            if sig is None:
                return None, False
            name = next(iter(spellings))
            # this version of the file is the one clang read, by every name
            held = ((self.pre.get(rp) == sig or sig[2] < before)
                    and all(_links_settled(n, rp, before, walked) for n in spellings))
            trusted = trusted and held
            if rp in srcs:
                state[rp] = srcs[rp]
                continue
            # a version this unit found steady, or one any unit of the process found in a header
            # only root can write (_SHARED_STEADY), is not scanned again
            shared = rp.startswith(parse_inputs.SKIP_PREFIXES)
            if steady.get(rp) != sig and not (shared and _shared_steady(rp, sig)):
                buf = _file_buffer(self.tu, C.conf.lib.clang_getFile(self.tu, name))
                # /usr and the venv are taken as fixed, as the parse cache takes them, so a
                # probe there finds what it found before (the class docstring's boundary)
                if buf is None or _volatile_text(buf, probes=not shared):
                    return None, False
                if held and shared and _root_only(rp):
                    _keep_shared_steady(rp, sig)
            if held:                         # else clang's bytes need not be this version's
                steady[rp] = sig
            state[rp] = sig
        return state, trusted

    def on_top(self, top) -> None:
        """Hear a top-level declaration before the walk enters it: note any definition in it
        that completes an earlier type in the main file (a header's lies before Φ)."""
        self._top, self._top_settled = top, None
        try:
            kid = top._kind_id
        except Exception:
            kid = None
        if kid is not None and kid not in _LATE_KINDS:
            return
        try:
            fp = _plain_end(top, self.rp_cache)[0]
        except Exception:
            fp = None
        if fp is not None and fp != self.main:
            return
        for d in (_completing_definitions(top) if kid is not None else (top,)):
            try:
                fp, end = _plain_end(d, self.rp_cache)
            except Exception:
                fp, end = None, _INF
            if fp is None or fp == self.main:
                self.late = max(self.late, end)
                if 0 <= self.phi <= end:
                    raise _StaleRecord()

    def record(self, key, fp: str, cur):
        """``(record, its key)`` for the function ``cur`` at ``key`` = (file, start, end) in this
        build: the previous build's record when the function is settled, else an empty one to
        fill. Only a first occurrence of a body can be settled."""
        n = self._occurrences.get(key, 0)
        self._occurrences[key] = n + 1
        rkey = (key, n)
        old = self.old_records.get(rkey)
        rec = {}
        if (old is not None and n == 0 and not old.get("fragile") and self._top_done()
                and self._ends_settled(cur)):
            rec = dict(old)
            self.settled.add(rkey)
        self.records[rkey] = rec
        return rec, rkey

    def answered_again(self, rkey, cur) -> bool:
        """Did a function that lies before Φ, whose record the previous build could not hand
        down because it read a type clang may complete later, get the same record again? Then
        its transforms read what they read in that build, save the types they watch, which
        keep a transform out of the bank (split_emit.seed_xf_cache)."""
        if rkey[1] != 0 or rkey in self.settled:
            return False
        old, new = self.old_records.get(rkey), self.records.get(rkey)
        if old is None or new is None or not (self._top_done() and self._ends_settled(cur)):
            return False
        return all(k in old and k in new and old[k] == new[k] for k in ("ft", "esc"))

    def probe(self, h, elig, probe_cfg: tuple, compute):
        """``compute()``, the inline-helper probe of ``h``'s eligible targets, or the previous
        build's answer to the same question for a settled helper."""
        ids = {id(t) for t in elig}
        k = (h.rkey, tuple(i for i, t in enumerate(h.targets) if id(t) in ids), probe_cfg)
        old = self.old_probes.get(k) if h.rkey in self.settled else None
        if old is not None and not old[1]:
            self.probes[k] = old
            return old[0]
        with watched_types() as fragile:
            got = compute()
        self.probes[k] = (got, bool(fragile))
        return got

    def save(self) -> None:
        if self.store is not None:
            self.store["collect"] = {"main": self.src, "cfg": self.cfg, "files": self.files,
                                     "trusted": self.trusted, "inc_end": self.inc_end,
                                     "late": self.late, "build": self.build,
                                     "records": self.records, "probes": self.probes}

    def _top_done(self) -> bool:
        if self._top_settled is None:
            self._top_settled = self._ends_settled(self._top)
        return self._top_settled

    def _ends_settled(self, cur) -> bool:
        if cur is None or self.phi < 0:
            return False
        try:
            fp, end = _plain_end(cur, self.rp_cache)
        except Exception:
            return False
        if fp is None:
            return False
        return end < self.phi if fp == self.main else self._settled_file(fp)

    def _settled_file(self, f: str) -> bool:
        # every header was entered before Φ (no #include line of the main file reaches it)
        return f != self.main


_INF = float("inf")
# A file whose modification time is this far before the parse began was not written during it
# (the kernel stamps files from a coarse clock that can lag time.time_ns() by milliseconds).
_WRITE_MARGIN_NS = 1_000_000_000


# The versions of headers in /usr and the venv (the toolkit, libstdc++, clang's own headers) that
# _CollectReuse._file_state found free of clock macros, by realpath -> _file_sig, least recently
# used first, for every unit the process parses: a second place to look after the unit's own store,
# which forgets them whenever a build parses afresh, as a serve's builds do. So every build
# read and scanned some 190 headers again: on a scratch serve on the host (2026-11-13, n=24
# rebuilds a template a side) collect:reuse took a rebuild's median 60 to 68 ms before and 4 to 6
# ms after. A header set is about 190 of them, so the cap keeps about ten. Only a header owned by
# root that no one else may write enters (_root_only), so no person's file does, and a forked
# worker inherits only such headers. A write that keeps all five stat fields (one through mmap)
# goes unseen, as in the unit's store; only root can write these files, and its package managers
# install a header as a new file. It needs none of the per-op reset serve/AGENTS.md asks of a
# module-level global, nor a serve_mode memo, because it holds no op's or person's state: only
# whether a shared header's exact version names a clock macro.
_SHARED_STEADY: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
_SHARED_STEADY_MAX = 2048
_SHARED_STEADY_LOCK = forksafe.fresh(threading.Lock())     # builds of several lanes share a process


def _shared_steady(rp: str, sig: tuple) -> bool:
    """Was this version of the shared header ``rp`` found steady before?"""
    with _SHARED_STEADY_LOCK:
        if _SHARED_STEADY.get(rp) != sig:
            return False
        _SHARED_STEADY.move_to_end(rp)
        return True


def _keep_shared_steady(rp: str, sig: tuple) -> None:
    with _SHARED_STEADY_LOCK:
        # make room first, so that a fork between two steps never inherits more than the cap
        _SHARED_STEADY.pop(rp, None)
        while len(_SHARED_STEADY) >= _SHARED_STEADY_MAX:
            _SHARED_STEADY.popitem(last=False)
        _SHARED_STEADY[rp] = sig


def _root_only(path: str) -> bool:
    """Is ``path`` owned by root with no write bit for its group or anyone else?"""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return st.st_uid == 0 and not st.st_mode & 0o022


def _file_sig(path: str) -> Optional[tuple]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    # the inode change time: a write that keeps an old modification time (cp -p, rsync -a,
    # tar x) still sets it to now
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev


def _links_settled(name: str, rp: str, before_ns: int, walked: Optional[dict] = None) -> bool:
    """Was every symbolic link on the path clang opened ``name`` by last changed before
    ``before_ns``? A link re-pointed while clang parsed, and back again after, leaves the file
    it resolves to (``rp``) as it was, though clang read another. ``walked`` memoizes the
    paths resolved so far in one build (the headers of one directory share its walk)."""
    path = name if os.path.isabs(name) else os.path.join(os.getcwd(), name)
    if ".." not in path.split(os.sep) and os.path.normpath(path) == rp:
        return True                          # no link on the way
    try:
        return _settled_target(path, before_ns, {} if walked is None else walked) is not None
    except (OSError, RecursionError):
        return False


def _settled_target(path: str, before_ns: int, walked: dict, hops: int = 0) -> Optional[str]:
    """``path`` resolved through its links, as the kernel resolves it (a `..` after a link
    leaves the link's target), or None when a link on the way changed at or after
    ``before_ns`` or the links loop."""
    if path in walked:
        return walked[path]
    head, last = os.path.split(path)
    if head == path:
        return path                          # the root
    out = base = _settled_target(head, before_ns, walked, hops)
    if base is not None and last == "..":
        out = os.path.dirname(base)
    elif base is not None and last not in ("", "."):
        out = os.path.join(base, last)
        st = os.lstat(out)
        if _stat.S_ISLNK(st.st_mode):
            target = os.readlink(out)
            out = (None if st.st_ctime_ns >= before_ns or hops >= 40 else _settled_target(
                os.path.join(base, target), before_ns, walked, hops + 1))
    walked[path] = out
    return out


def _pre_parse_sigs(store: Optional[dict], root: str, budget: int = 4096) -> dict:
    """The files just before this build's parse (_CollectReuse._file_state): each one the
    previous build of this cached unit included, and the project root's (as far as ``budget``
    entries go: the first build after a fresh parse has no previous list)."""
    prev = store.get("collect") if store is not None else None
    files = prev.get("files") if prev is not None else None
    out = {p: _file_sig(p) for p in files} if files else {}
    stack = [root]
    while stack and budget > 0:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    budget -= 1
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False) and e.path not in out:
                        out[e.path] = _file_sig(e.path)
        except OSError:
            continue
    return out

# what clang reads as line splices, between any two characters of a directive
_SPLICED = _SPLICES


def _spliced(word: bytes) -> bytes:
    return _SPLICED.join(re.escape(bytes([c])) for c in word)


# an #include, #include_next, #import or #embed (or %:, ??= for the #), across whatever clang
# skips after the # (split_collect._PP_GAP) and splices, wherever it stands: in a comment or a
# skipped block it only costs reuse
_INCLUDE_DIRECTIVE = re.compile(
    _HASH + _PP_GAP + rb"(?:" + b"|".join(_spliced(w) for w in (b"include", b"import", b"embed"))
    + b")", re.S)
# an #embed, whose resource no recorded file state covers
_EMBED_DIRECTIVE = re.compile(_HASH + _PP_GAP + _spliced(b"embed"), re.S)
# a line that a splice continues: a backslash, then only blanks
_CONTINUED = re.compile(rb"\\[ \t\f\v]*\r?$")


def _include_end(src: bytes) -> float:
    """Where the last #include line of ``src`` ends at the latest (-1 without one)."""
    if b"??/" in src:
        return _INF                          # a trigraph splice: no line end is certain
    end: float = -1
    for m in _INCLUDE_DIRECTIVE.finditer(src):
        end = max(end, _directive_end(src, m.start()))
    return end


def _directive_end(src: bytes, off: int) -> float:
    """Where the directive line holding ``off`` ends at the latest: past any block comment it
    opens and any line splice."""
    pos = off
    while True:
        nl = src.find(b"\n", pos)
        nl = len(src) if nl < 0 else nl
        line = src[pos:nl]
        c = line.find(b"/*")
        if c >= 0:
            close = src.find(b"*/", pos + c + 2)
            if close < 0:
                return _INF
            pos = close + 2
            continue
        if _CONTINUED.search(line) or b"??/" in line:
            if nl >= len(src):
                return _INF
            pos = nl + 1
            continue
        return nl


_SCOPE_KINDS = frozenset(k.value for k in (C.CursorKind.NAMESPACE, C.CursorKind.LINKAGE_SPEC,
                                           C.CursorKind.UNEXPOSED_DECL))
_RECORD_DEF_KINDS = frozenset(k.value for k in (
    C.CursorKind.STRUCT_DECL, C.CursorKind.CLASS_DECL, C.CursorKind.UNION_DECL,
    C.CursorKind.ENUM_DECL, C.CursorKind.CLASS_TEMPLATE,
    C.CursorKind.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION))
_LATE_KINDS = _SCOPE_KINDS | _RECORD_DEF_KINDS
_PLAIN_RECORD_KINDS = frozenset(k.value for k in (C.CursorKind.STRUCT_DECL,
                                                  C.CursorKind.CLASS_DECL, C.CursorKind.UNION_DECL))
_PARTIAL_SPEC_ID = C.CursorKind.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION.value


def _completing_definitions(cur) -> list:
    """The namespace-scope definitions in ``cur`` that complete a type the code before them could
    name: a record declared earlier, or a template specialization (named without a declaration
    of its own). One that cannot be read counts as such."""
    out: list = []
    stack = [cur]
    while stack:
        c = stack.pop()
        try:
            k = c._kind_id
            if k in _SCOPE_KINDS:
                stack.extend(fast_children(c))
                continue
            if k not in _RECORD_DEF_KINDS or not c.is_definition():
                continue
            if (k == _PARTIAL_SPEC_ID or c.canonical != c
                    or k in _PLAIN_RECORD_KINDS and "<" in c.displayname):   # specialization
                out.append(c)
        except Exception:
            out.append(c)
    return out


def _plain_end(cur, rp_cache: dict) -> Tuple[Optional[str], float]:
    """``(realpath of the file, offset)`` where ``cur``'s extent ends. The offset is infinite
    when the end is not a plain file location: libclang leaves a macro argument's end a macro
    location, whose offset is the macro's start."""
    lib = C.conf.lib
    loc = lib.clang_getRangeEnd(lib.clang_getCursorExtent(cur))
    (ef, ek, eo), (_sf, sk, so) = _loc_parts(_EXPANSION_LOC, loc), _loc_parts(_SPELLING_LOC, loc)
    if not ek:
        return None, _INF
    fp = _realpath_cached(C.File(ef).name, rp_cache)
    return fp, (eo if (ek, eo) == (sk, so) else _INF)


def _typed_loc_fn(name: str):
    fn = getattr(C.conf.lib, name)
    fn.argtypes = [C.SourceLocation, ctypes.POINTER(C.c_object_p),
                   ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
                   ctypes.POINTER(ctypes.c_uint)]
    fn.restype = None
    return fn


_EXPANSION_LOC: list = []
_SPELLING_LOC: list = []


def _loc_parts(holder: list, loc) -> tuple:
    """``(CXFile, its address or None, offset)`` of ``loc`` as the held libclang call reads it."""
    if not holder:
        holder.append(_typed_loc_fn("clang_getExpansionLocation" if holder is _EXPANSION_LOC
                                    else "clang_getSpellingLocation"))
    f, line, col, off = C.c_object_p(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    holder[0](loc, ctypes.byref(f), ctypes.byref(line), ctypes.byref(col), ctypes.byref(off))
    return f, (ctypes.cast(f, ctypes.c_void_p).value if f else None), off.value


@dataclass
class TreeSplitPrep:
    """The disable-independent, parse-once state of a tree split: verify's salvage loop emits
    many variants from one prep (llm.c parse ~0.7 s, an emit ~0.2 s)."""
    main_path: str
    root: str
    parse_mode: str
    proj_files: List[str]
    srcs: dict
    rel: dict
    targets_by_file: dict
    jump_guard: set
    prefix: str
    base_notes: List[str]
    err_by_file: dict
    num_targets: int
    split_store_index: bool
    split_builtin_reads: bool
    split_inline_helpers: bool = False
    defines: Tuple[str, ...] = ()   # part of the xf-reuse key
    # The TU keeps every cursor in targets_by_file valid and tells the parse cache to leave
    # it alone. Drop a prep as soon as its build is done: a live one costs the next build
    # about 1 s of cold parse and 200 MB of held AST.
    _tu: object = None
    # tree-wide escape union for the order hoist; None = some body failed analysis
    escaped_locals: object = None
    # Focus mode: every other __global__ body interior is blanked at emit time; braces and
    # signature stay because host code may take a kernel's address. Measured 15.1 MB ->
    # 96 KB of cubin on the instrument path.
    focus: Tuple[str, ...] = ()
    # every __global__ definition as (project-relative file, name), in walk order
    global_kernels: list = field(default_factory=list)
    # abs file -> macro use ranges, filled on first need and shared by every emit
    _macro_uses_by_file: dict = field(default_factory=dict)
    # abs file -> [(start, end)] byte ranges to blank
    dead_by_file: dict = field(default_factory=dict)
    # Prune only when every requested kernel was found and no device body launches a kernel;
    # otherwise the tree is exactly the unfocused one and focus_note says why.
    focus_prune: bool = False
    focus_note: str = ""
    # make_xform memo shared by every emit: (global_idx, hoist) -> (xform | None, notes,
    # pickled xform | None, read a type a later part of the unit can change)
    xf_cache: dict = field(default_factory=dict)
    # global target -> rewrite classes, gathered over this prep's emits (split_emit.classify_xform)
    target_classes: dict = field(default_factory=dict)
    # The transform bank's view (split_emit.seed_xf_cache): each target's (function record key,
    # index), the targets of the functions _CollectReuse settled, and (this build, the build
    # whose records those reuse) in the parse-cache store.
    xf_keys: dict = field(default_factory=dict)
    xf_settled: frozenset = frozenset()
    xf_lineage: tuple = (None, None)

    def release(self) -> None:
        """Let go of the TU and every cursor into it once the build is done with this prep.

        The verified build's closures keep the prep in a reference cycle, and the TU's own cursor
        memos hold the TU, so without this each build's TU (about 30 MiB of libclang memory)
        waits for a full gc pass, which the serve's thresholds make rare. Dropping the
        memos here lets reference counting free the TU once the parse cache lets go of it."""
        tu, self._tu = self._tu, None
        self.targets_by_file, self._macro_uses_by_file, self.xf_cache = {}, {}, {}
        if tu is not None:
            clang_setup.drop_tu_caches(tu)

    # A prep that dies by reference counting (a refinement's, split_tree's) releases its TU too:
    # whoever hangs cursor memos on a TU drops them when it is done with it, since the parse cache
    # drops them only before it reparses a unit. release() must never take _PARSE_CACHE_LOCK or
    # call into libclang (beyond disposing of a TU nothing holds): it can run inside another
    # build's gc pass.
    __del__ = release

    def macro_uses(self, abs_file: str) -> dict:
        mu = self._macro_uses_by_file.get(abs_file)
        if mu is None:
            mu = self._macro_uses_by_file[abs_file] = _macro_use_ranges(
                self._tu, os.path.realpath(abs_file), None,
                self.srcs.get(abs_file))
        return mu


def split_tree(path: str, project_root: Optional[str] = None,
               shadow_dir: Optional[str] = None, arch: int = 890,
               extra_includes: Optional[List[str]] = None,
               comments: bool = True, disable=None,
               parse_mode: str = "auto",
               split_store_index: bool = True,
               split_builtin_reads: bool = False,
               split_inline_helpers: bool = False,
               focus: Optional[List[str]] = None,
               defines: Optional[List[str]] = None) -> TreeSplitResult:
    """Split the project-file closure of one TU into a shadow tree (main file first; external
    headers stay original)."""
    prep = prepare_tree_split(path, project_root, arch, extra_includes, parse_mode,
                              split_store_index, split_builtin_reads, split_inline_helpers,
                              focus, defines)
    return emit_tree_split(prep, shadow_dir=shadow_dir, comments=comments, disable=disable)


def prepare_tree_split(path: str, project_root: Optional[str] = None, arch: int = 890,
                       extra_includes: Optional[List[str]] = None, parse_mode: str = "auto",
                       split_store_index: bool = True, split_builtin_reads: bool = False,
                       split_inline_helpers: bool = False, focus: Optional[List[str]] = None,
                       defines: Optional[List[str]] = None, cancel_check=None) -> TreeSplitPrep:
    """Parse and collect targets once (the disable-independent half of :func:`split_tree`).

    ``cancel_check(where)`` raises to stop between the parse and the collect and every 16 functions
    of the collect, the parts of a cancelled build that would otherwise run to the end.

    A build parses with clang_setup.get_local_index (a light unit) unless its main file needs the
    full index (_FULL_INDEX_MAINS). Both give the same prep. A full unit lists the toolkit PCH's
    ~22 000 top-level cursors, which the walks below visit on every build only to find each one
    foreign, and with a precompiled preamble its inclusion listing loads every PCH source entry
    too (together 100-200 ms of a 200-350 ms build). A light unit lists only its own, and the
    rest of the facts come from elsewhere:
      * what the PCH's cursors tell (its inclusion directives' names, for the collect's file
        state) from clang_setup.pch_facts, read once per PCH; a PCH with a file inside the
        project root or a declaration without a file, which the walk would enter, takes the full
        index;
      * the light unit has no preamble, since the exclusion hides a preamble's cursors as it
        hides the PCH's, so its reparse reads the main file's headers again: one with more than
        _LIGHT_MAX_CHILDREN top-level cursors of its own (big headers outside the PCH) takes the
        full index from its next build, where a reparse reuses the preamble;
      * a full unit with a preamble lists the files the preamble includes first and last
        first, and leaves out those the main file itself includes after it, so _project_files
        gives both kinds of unit one inclusion listing (clang_setup.tu_list_as_full), from
        where clang would end that preamble (clang_setup.preamble_stop) and the main file's
        inclusion directives after it. Where the bound is subtle (a line splice, a digraph or
        trigraph, a '#' without its name on its line, a directive that a comment keeps from
        starting its line) the build takes the full index rather than porting more of clang;
      * a fatal error silences the diagnostics after it in the light unit's one pass, but not
        in a full unit's parse after a preamble that holds the error, so a parse with a fatal
        error, or with a missing header the stand-ins answer, takes the full index;
      * without the toolkit PCH (the shim parse mode, LINEINFO_SPLIT_NO_PCH) a light unit would
        parse every toolkit header on each build, so such a build takes the full index;
      * the light list adds function template instantiations, which split_collect drops
        (_instantiated_at_top), and lacks the specializations of variable templates declared
        outside any namespace, which matter only when the template's initializer brings in a
        class (split_collect._may_define_a_class, NeedFullIndex). It also lacks what a full
        list has only from clang's error recovery or as a by-product of another declaration: a
        tag first named in an elaborated type specifier, an anonymous union's record. None of
        these holds a function
        but a record whose definition is itself an error (a member function of an anonymous
        struct, a type defined inside sizeof), which nvcc rejects as well, so no build that
        compiles splits differently: the documented gap."""
    main_abs = os.path.realpath(path)
    again = False
    while True:
        try:
            if _LIGHT_SPLIT and main_abs not in _FULL_INDEX_MAINS:
                try:
                    return _prepare_tree_split(
                        path, project_root, arch, extra_includes, parse_mode, split_store_index,
                        split_builtin_reads, split_inline_helpers, focus, defines, cancel_check,
                        True)
                except NeedFullIndex as e:
                    # a cause of this build only keeps the main file on the light index, and its
                    # light unit stays cached where the parse cache holds two units or more
                    # (KSCOPE_PARSE_CACHE); at one, the full unit takes the slot, so the next
                    # build's light unit parses afresh
                    if not e.this_build:
                        _FULL_INDEX_MAINS.add(main_abs)
                        clang_setup.parse_cache_forget(main_abs, local_only=True)
            return _prepare_tree_split(
                path, project_root, arch, extra_includes, parse_mode, split_store_index,
                split_builtin_reads, split_inline_helpers, focus, defines, cancel_check, False)
        except SourceGoneDuringParse:
            # a file moved under the parse (a checkout, say): parse afresh once, then refuse
            clang_setup.parse_cache_forget(main_abs)
            if again:
                raise
            again = True


# Off: every build parses with the full index (prepare_tree_split); the tests' reference.
_LIGHT_SPLIT = True
# A light unit with more top-level cursors of its own than this reparses its headers more slowly
# than a full unit with a preamble walks the PCH (measured on 118 sources: light wins below about
# 4 000, loses above about 5 500).
_LIGHT_MAX_CHILDREN = 5000
# main files (realpaths) whose builds take the full index, for the life of the process
_FULL_INDEX_MAINS: set = set()


def _prepare_tree_split(path: str, project_root: Optional[str], arch: int,
                        extra_includes: Optional[List[str]], parse_mode: str,
                        split_store_index: bool, split_builtin_reads: bool,
                        split_inline_helpers: bool, focus: Optional[List[str]],
                        defines: Optional[List[str]], cancel_check, light: bool
                        ) -> TreeSplitPrep:
    main_abs = os.path.realpath(path)
    root = os.path.realpath(project_root or os.path.dirname(os.path.abspath(path)))
    from rsi_core.serve_mode import local_memo_path

    def in_root(p: str) -> bool:
        # rstrip: a root of "/" would build the never-matching "//"
        return (p == root or p.startswith(root.rstrip(os.sep) + os.sep)) and not local_memo_path(p)
    if not in_root(main_abs):
        raise ValueError(f"{path} does not lie under project root {root}")
    mode, args = _parse_args(arch, extra_includes, defines, parse_mode)
    # without the toolkit PCH a light unit would parse the toolkit again on every build
    light = light and clang_setup.pch_enabled(args)
    index = clang_setup.get_local_index() if light else get_index()
    with open(path, "rb") as f:
        main_src = f.read()
    # a file that is not UTF-8 is refused by name before the parse, never stored as replaced text
    source_text.utf8_text(main_src, os.path.relpath(main_abs, root))
    parse_ns = time.time_ns()
    pre = _pre_parse_sigs(clang_setup.cached_store(
        path, args, C.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD, local=light), root)
    # a separate stage so "is the front end slow or are we" has an honest answer
    with stages.span(stages.PARSE):
        tu, stand_ins = clang_setup.parse_cached(
            index, path, args, [(path, main_src)],
            C.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)
    if light:
        _require_local_walk(tu, stand_ins, in_root)
    if cancel_check is not None:
        # a build cancelled during the parse (its source did not compile) stops here
        try:
            cancel_check("the libclang parse")
        except BaseException:
            # The build keeps the exception, whose traceback keeps this frame: without this it would
            # keep the TU too, and the parse cache reparses only a TU nothing else holds.
            tu = stand_ins = None
            raise
    rp_cache: dict = clang_setup.tu_realpaths(tu)     # the deps record's names are in it
    proj_files = _project_files(tu, main_abs, in_root, rp_cache, main_src)
    lost = _listing_lost(tu, proj_files, in_root, rp_cache)
    if lost is not None:
        clang_setup.drop_tu_caches(tu)            # as below: the listing's memos hold the TU
        tu = stand_ins = None
        raise SourceGoneDuringParse(
            f"{lost} was gone when the build listed the files its parse read, so the split would "
            "leave its code out; build again once the project's files stop changing")
    srcs = {main_abs: main_src}
    for p in proj_files[1:]:
        with open(p, "rb") as f:
            srcs[p] = f.read()
    rel = {p: os.path.relpath(p, root).replace(os.sep, "/") for p in proj_files}
    try:
        for p in proj_files[1:]:
            source_text.utf8_text(srcs[p], rel[p])
    except source_text.SourceNotUtf8:
        clang_setup.drop_tu_caches(tu)            # as above: the listing's memos hold the TU
        tu = stand_ins = None
        raise
    err_by_file, notes = _parse_notes(
        tu, stand_ins, srcs,
        lambda file: _realpath_cached(file.name, rp_cache) if file is not None else None, tree=True)
    # A clock macro, a __has_include or an #embed in a project file, or in the arguments (a -D
    # define), lets two parses of the same bytes differ (_CollectReuse._file_state looks in the
    # other files).
    clock = (any(_volatile_text(b) for b in srcs.values())
             or any(_volatile_text(os.fsencode(a)) for a in args))
    notes0 = list(notes)

    def collect(may_reuse: bool):
        with stages.part("collect:reuse"):
            reuse = (_CollectReuse(tu, main_abs, main_src, (root, bool(split_inline_helpers)),
                                   rp_cache, srcs, pre, parse_ns, volatile=clock or not may_reuse)
                     if _COLLECT_REUSE else None)
        walk = _TreeWalk(tu, srcs, rel, proj_files, err_by_file, rp_cache, split_inline_helpers,
                         focus, notes, reuse)
        cur = None
        try:
            with stages.part("collect:walk"):
                for i, cur in enumerate(walk_in_files(
                        tu, srcs.__contains__, rp_cache,
                        on_top=reuse.on_top if reuse is not None else None)):
                    if cancel_check is not None and i % 16 == 15:
                        cancel_check("the split's target collection")
                    walk.function(cur)
        except BaseException:
            # A kept traceback keeps this frame too: let go of its cursors. The records collected
            # so far go with it, since only a finished build saves them (_CollectReuse.save).
            reuse = walk = cur = None
            raise
        return reuse, walk
    with stages.span("collect"):
        try:
            try:
                reuse, walk = collect(True)
            except _StaleRecord:
                notes[:] = notes0
                reuse, walk = collect(False)
        except BaseException:
            # as above: a kept traceback must not keep the TU through this frame's cursors, nor
            # the TU itself through the cursor memos this build hung on it, which no prep will
            # release now
            clang_setup.drop_tu_caches(tu)
            tu = stand_ins = err_by_file = None
            raise
    focus_prune, focus_note = walk.focus.decide(notes)
    prefix = _pick_prefix("\n".join(srcs[p].decode("utf-8", "replace") for p in proj_files))
    if walk.helpers:
        # "referenced" is tree-wide: the use table is the union over every device-code file
        uses: dict[str, list] = {}
        for fp, fobj in walk.file_objs.items():
            for nm, offs in _identifier_use_offsets(tu, fobj, srcs[fp]).items():
                uses.setdefault(nm, []).extend((fp, o) for o in offs)
        probe_cfg = (None if walk.escaped is None else frozenset(walk.escaped), prefix,
                     bool(split_store_index), bool(split_builtin_reads))

        def probe(h: _Helper, elig):
            f = h.fp
            def compute():
                return _helper_probe(
                    srcs[f], f, prefix, elig, split_store_index, split_builtin_reads,
                    walk.escaped, lambda: _macro_use_ranges(tu, os.path.realpath(f), None, srcs[f]))
            return reuse.probe(h, elig, probe_cfg, compute) if reuse is not None else compute()
        _decide_helpers(walk.helpers, uses, walk.jump_guard, notes, probe)
    if reuse is not None:
        reuse.save()
    if light and len(_tu_top_children(tu)) > _LIGHT_MAX_CHILDREN:
        _FULL_INDEX_MAINS.add(main_abs)     # this build stands; the next reuses a preamble
        clang_setup.parse_cache_forget(main_abs, local_only=True)
    return TreeSplitPrep(
        main_path=path, root=root, parse_mode=mode, proj_files=proj_files,
        srcs=srcs, rel=rel, targets_by_file=walk.targets_by_file,
        jump_guard=walk.jump_guard, prefix=prefix, base_notes=notes,
        err_by_file=err_by_file, num_targets=walk.n,
        split_store_index=split_store_index,
        split_builtin_reads=split_builtin_reads,
        split_inline_helpers=split_inline_helpers, _tu=tu,
        escaped_locals=walk.escaped,
        focus=tuple(walk.focus.want), dead_by_file=walk.focus.dead_by_file,
        focus_prune=focus_prune, focus_note=focus_note,
        global_kernels=walk.focus.global_kernels, defines=tuple(defines or ()),
        xf_keys=walk.xf_keys, xf_settled=frozenset(walk.xf_settled),
        xf_lineage=(reuse.build, reuse.prev_build) if reuse is not None else (None, None))


class SourceGoneDuringParse(FileNotFoundError):
    """A named refusal: a file the parse read was gone when the build listed what the parse read
    (:func:`_listing_lost`), twice in a row (prepare_tree_split parses afresh once first)."""


def _listing_lost(tu, proj_files: List[str], in_root, rp_cache: dict) -> Optional[str]:
    """What the inclusion listing of a full unit lost, or None. A unit with a precompiled preamble
    lists the preamble's inclusions from its source entries, which clang loads only after the
    parse, and it leaves out without a word an entry whose file is gone by then: a project header
    removed in that window (a checkout, say) left the project files with its targets, and the
    split came out without them. The preprocessing record names the file of every
    inclusion directive, read later still, so a directive's file that the listing lacks, or one
    that can no longer be read, may have been lost (:func:`_lost_in_project_files` decides). A light
    unit, and a full unit without a precompiled preamble (the parse cache off), read every project
    file in their parse, so their listing loses none, and the check is skipped: _pp_scan alone
    cost 43 to 321 ms of such a build. So is a parse that stopped at a fatal error (a
    missing or unreadable header, an inclusion nested too deep), which never entered the files
    after it: their directives are in the record and their files in no listing, and the error has
    its own note."""
    if clang_setup.tu_is_local(tu) or not clang_setup.tu_full_preamble(tu):
        return None
    if any(d.severity >= C.Diagnostic.Fatal for d in tu.diagnostics):
        return None
    listed = set(proj_files)
    for name in _pp_scan(tu)[1]:
        if name is None:
            break
        rp = _realpath_cached(name, rp_cache)
        if rp not in listed and in_root(rp) and not rp.startswith(parse_inputs.SKIP_PREFIXES):
            break
    else:
        return None
    return _lost_in_project_files(tu, listed, in_root, rp_cache)


def _lost_in_project_files(tu, listed: set, in_root, rp_cache: dict) -> Optional[str]:
    """The file an inclusion directive in a project file names that the listing (``listed``, the
    project files) lacks, or the name the directive spells when its file cannot be read now (the
    parse, which had no fatal error, did read it). A directive with an error on its line is left
    out: the parse refused to enter its file (an inclusion nested too deep) and said so. A
    directive outside the
    project files is left out: ``<built-in>``'s -include of the compat headers or a toolkit
    header's, whose files the split does not read even where the temp directory lies inside the
    project root, as a person's backend has it. The listing holds a file once, under the
    name the parse first met it by, so a file is matched by device and inode: two hard links to
    one header (``#pragma once`` skips the second) are one file."""
    def file_id(path):
        from .statkey import inode_key
        try:
            return inode_key(os.stat(path))
        except OSError:
            return None
    ids = errors = None

    def explained(at, line) -> bool:
        nonlocal errors
        if errors is None:
            errors = set()
            for d in tu.diagnostics:
                with contextlib.suppress(Exception):
                    if d.severity >= C.Diagnostic.Error and d.location.file is not None:
                        errors.add((_realpath_cached(d.location.file.name, rp_cache),
                                    d.location.line))
        return (at, line) in errors
    scan = _pp_scan(tu)
    for c in scan[3] + [c for _count, c in scan[4]]:
        try:
            where = c.location.file
            at = None if where is None else _realpath_cached(where.name, rp_cache)
            if at is None or not in_root(at):
                continue
        except Exception:
            continue
        try:
            name = c.get_included_file().name       # cindex raises for a file it cannot read
        except Exception:
            name = None
        if name is not None:
            rp = _realpath_cached(name, rp_cache)
            if rp in listed or not in_root(rp) or rp.startswith(parse_inputs.SKIP_PREFIXES):
                continue
            if ids is None:
                ids = {file_id(p) for p in listed} - {None}
            if file_id(rp) in ids:
                continue
        with contextlib.suppress(Exception):
            if explained(at, c.location.line):
                continue
            return rp if name is not None else repr(c.spelling)
        return "a file an inclusion directive names"
    return None


def _project_files(tu, main_abs: str, in_root, rp_cache: dict,
                   main_src: Optional[bytes] = None) -> List[str]:
    """Project files in the order the inclusion listing first names them, main first. A unit with
    a precompiled preamble lists the inclusions made in the preamble first and in reverse (they
    come from its loaded source entries, which clang stores last first), then the rest in order.
    libclang leaves out the inclusions the main file itself makes after the preamble, so the
    main file's inclusion directives give them back (clang_setup.tu_list_as_full) before
    anything reads the listing: a header the main file includes after a declaration is a
    project file too. A light unit (clang_setup.get_local_index) has no preamble, so it is
    given the same listing (``main_src``: the main file's bytes)."""
    if main_src is not None and clang_setup.tu_full_preamble(tu):
        clang_setup.tu_list_as_full(tu, main_abs, *_after_preamble(tu, main_abs, rp_cache,
                                                                    main_src))
    proj_files: List[str] = [main_abs]
    for inc, _src, _off in clang_setup.tu_includes_at(tu):
        try:
            rp = _realpath_cached(clang_setup.tu_include_name(inc), rp_cache)
        except Exception:
            continue
        if in_root(rp) and rp not in proj_files:
            proj_files.append(rp)
    return proj_files


def _after_preamble(tu, main_abs: str, rp_cache: dict, main_src: bytes) -> tuple:
    """``(stop, after)``: where the precompiled preamble ends in the main file (0: no
    preamble), and ``(offset, included file name, inner)`` of each of the main file's inclusion
    directives at or after it, which a full unit's listing leaves out. ``inner`` holds
    ``(including file name, included file name)`` of each other inclusion directive the
    preprocessor read after that one and before the main file's next. A full unit's listing
    holds all the earlier ones, so it needs the bound only when a directive is missing, and only
    up to the last missing one; a light unit's bound is where a full unit's would be."""
    scan = _pp_scan(tu)
    incs = []
    for i, c in enumerate(scan[3]):
        try:
            # where the directive names its file (a comment is a token too), as the listing
            # locates an inclusion that names its file itself
            toks = [t for t in c.get_tokens() if t.kind != C.TokenKind.COMMENT]
            ext = c.extent
            incs.append((i, ext.start.offset, ext.end.offset, toks[2].extent.start.offset,
                         c.get_included_file().name))
        except Exception:
            continue
    if clang_setup.tu_is_local(tu):
        stop = _preamble_stop(tu, main_abs, rp_cache, main_src)
    else:
        listed = []
        for _inc, src, off in clang_setup.tu_includes_at(tu):
            try:
                if (off is not None and _realpath_cached(clang_setup.tu_include_name(src),
                                                         rp_cache) == main_abs):
                    listed.append(off)
            except Exception:
                continue
        listed.sort()

        def has_entry(lo: int, hi: int) -> bool:
            # an inclusion whose name a macro gives is located at the macro's end
            at = bisect.bisect_left(listed, lo)
            return at < len(listed) and listed[at] <= hi

        missing = [off for _i, lo, hi, off, _name in incs if not has_entry(lo, hi)]
        if not missing:
            return 0, []
        stop = clang_setup.preamble_stop(tu, main_abs, main_src, max(missing) + 1)[0]
    later = [d for d in incs if d[3] >= stop]
    runs: dict = {d[0] + 1: [] for d in later}
    if runs:
        for n, c in scan[4]:
            run = runs.get(n)
            if run is None:
                continue
            try:
                run.append((c.location.file.name, c.get_included_file().name))
            except Exception:
                continue
    return stop, [(off, name, runs[i + 1]) for i, _lo, _hi, off, name in later]


def _preamble_stop(tu, main_abs: str, rp_cache: dict, main_src: bytes) -> int:
    """Where a full unit's precompiled preamble would end in the main file (0: it would have
    none): no later than the main file's first top-level declaration, which bounds the tokens to
    read. Raises NeedFullIndex where clang_setup.preamble_stop cannot vouch for the bound, or
    the full unit would misread the line after its preamble."""
    limit = len(main_src)
    for c in _tu_top_children(tu):
        if c.kind.is_preprocessing():
            continue
        try:
            fp, start = _plain_start(c, rp_cache)
        except Exception:
            continue
        if fp == main_abs:
            limit = min(limit, start)
            break
    stop, refusal = clang_setup.preamble_stop(tu, main_abs, main_src, limit)
    if refusal is not None:
        raise NeedFullIndex(refusal)
    return stop


def _plain_start(cur, rp_cache: dict) -> Tuple[Optional[str], float]:
    """``(realpath of the file, offset)`` where ``cur``'s extent starts, at its expansion."""
    loc = C.conf.lib.clang_getRangeStart(C.conf.lib.clang_getCursorExtent(cur))
    f, _key, off = _loc_parts(_EXPANSION_LOC, loc)
    if not f:
        return None, _INF
    return _realpath_cached(C.File(f).name, rp_cache), off


class _Focus:
    """Focus mode's plan, collected by the same walk: every __global__ body to blank but the
    requested kernels', and the device-side launches that forbid pruning. Only a focus
    request pays for the launch-macro scan."""

    def __init__(self, focus, srcs: dict, proj_files: List[str]):
        self.want = [str(f).strip() for f in (focus or []) if str(f).strip()]
        self.names = set(self.want)
        self.seen: set = set()
        self.global_kernels: list = []        # (project-relative file, name), walk order
        self.dead_by_file: dict = {}
        self.n_blanked = 0
        self.launch_tok: List[str] = []
        self.dp_launch = False
        self.macro_re = _launch_macro_matcher(
            _launch_macro_names(srcs[p] for p in proj_files)) if self.names else None

    def body(self, span: bytes) -> None:
        """A device body: does it launch a kernel, by a token or a macro?"""
        if not self.names:
            return
        hits = _launch_tokens_in(span)
        if self.macro_re is not None:
            hits += [m.decode() + "(macro)" for m in sorted(set(self.macro_re.findall(span)))]
        for t in hits:
            self.dp_launch = True
            if t not in self.launch_tok:
                self.launch_tok.append(t)

    def kernel(self, rel: str, fp: str, cur, body) -> None:
        """A __global__ definition: a legal focus target, and the evidence in a "no such
        kernel" note."""
        self.global_kernels.append((rel, cur.spelling))
        if not self.names:
            return
        if cur.spelling in self.names:
            self.seen.add(cur.spelling)
        else:
            # braces kept: the symbol must stay launchable by name
            ia = body.extent.start.offset + 1
            self.dead_by_file.setdefault(fp, []).append(
                (ia, max(ia, body.extent.end.offset - 1)))
            self.n_blanked += 1

    def decide(self, notes: List[str]) -> Tuple[bool, str]:
        """-> (prune, note). Every requested name must be a __global__ seen in the tree: a
        typo would otherwise blank every kernel, including the one meant to be kept."""
        if not self.names:
            return False, ""
        unknown = sorted(self.names - self.seen)
        kept = ", ".join(sorted(self.seen)) or "<none>"
        if unknown:
            have = ", ".join(sorted({k for _f, k in self.global_kernels})[:16]) or "<none>"
            note = ("focus: no such __global__ definition in this project tree: "
                    + ", ".join(unknown) + " — nothing pruned (a blanked tree without the requested "
                    "kernel would be a different program); this tree defines: " + have)
        elif self.dp_launch:
            note = ("focus: DEVICE-side kernel-launch token(s) " + ", ".join(self.launch_tok)
                    + " in this tree — non-focused kernels NOT pruned (dynamic parallelism: a "
                    "blanked kernel keeps its symbol, so a device-side launch would still reach "
                    "it and run an empty kernel)")
        elif not self.dead_by_file:
            note = f"focus: {kept} is the only __global__ definition in the tree — nothing to blank"
        else:
            note = (f"focus: {kept} kept; {self.n_blanked} other kernel body/bodies emitted blank "
                    f"across {len(self.dead_by_file)} file(s)")
        notes.append(note)
        return not unknown and not self.dp_launch and bool(self.dead_by_file), note


class _TreeWalk(_Walk):
    """The tree split's walk over every project file's device functions (targets numbered
    tree-wide), with the clang File of each file with device code and the focus plan."""

    def __init__(self, tu, srcs: dict, rel: dict, proj_files: List[str], err_by_file: dict,
                 rp_cache: dict, split_inline_helpers: bool, focus, notes: List[str],
                 reuse: Optional["_CollectReuse"] = None):
        super().__init__(rp_cache, split_inline_helpers, notes)
        self.tu = tu
        self.reuse = reuse
        self.srcs, self.rel, self.err_by_file = srcs, rel, err_by_file
        self.targets_by_file = {p: [] for p in proj_files}   # file -> [(gidx, tag, node)]
        self.xf_keys: dict = {}             # gidx -> (function record key, index in it)
        self.xf_settled: set = set()        # gidx of the targets of settled functions
        self.file_objs: dict = {}
        self.focus = _Focus(focus, srcs, proj_files)
        self._cx_probes: dict = {}          # project file -> constexpr-macro probe

    def _cx_probe(self, fp: str):
        p = self._cx_probes.get(fp)
        if p is None:
            p = self._cx_probes[fp] = _macro_constexpr_probe(
                self.tu, os.path.realpath(fp), None, self.srcs.get(fp))
        return p

    def function(self, cur) -> None:
        if safe_kind(cur) not in FUNC_KINDS or not cur.is_definition():
            return
        srcs = self.srcs
        locf = cur.location.file
        fp = _realpath_cached(locf.name, self.rp_cache) if locf is not None else None
        if fp not in srcs or not is_device_fn(cur):
            return
        key = (fp, cur.extent.start.offset, cur.extent.end.offset)
        rec, rkey = self.reuse.record(key, fp, cur) if self.reuse is not None else (None, key)
        body = self._body(key, cur, srcs[fp], rec)
        if body is None:
            return
        self.focus.body(srcs[fp][body.extent.start.offset: body.extent.end.offset])
        if is_global_fn(cur):
            self.focus.kernel(self.rel[fp], fp, cur, body)
        where = f"{self.rel[fp]}: "
        ft = _function_targets(cur, body, srcs[fp], self._cx_probe(fp),
                               self.split_inline_helpers, self.notes, where, rec)
        if ft is None:
            return
        # Every file with device code, not only helper files: a header helper's call site
        # lives in the .cu. `locf` is the File `fp` came from, so offsets match srcs[fp].
        self.file_objs.setdefault(fp, locf)
        nums = self._number(ft, where, cur, (fp, cur.location.offset), fp,
                            self.err_by_file.get(fp) or [], rkey=rkey)
        self.targets_by_file[fp] += [(g, t, n) for g, (t, n) in zip(nums, ft.targets)]
        settled = self.reuse is not None and (rkey in self.reuse.settled
                                              or self.reuse.answered_again(rkey, cur))
        for i, g in enumerate(nums):
            self.xf_keys[g] = (rkey, i)
            if settled:
                self.xf_settled.add(g)


def real_dirs(top: str, rel_dir: str, project: Optional[str] = None) -> None:
    """Make each directory of ``rel_dir`` under ``top`` a real directory. A link there, which an
    older build may have left, is removed first, so nothing is written through it into the
    project or another tree. ``top`` itself is made a real directory when it is a link that leads
    to no directory, into ``project`` or to one that holds it. A link that puts the tree on another
    disk stands, and since a file there may be a hard link into the project, every writer into the
    tree unlinks a file before it writes it."""
    while len(top) > 1 and top.endswith((os.sep, os.sep + ".")):
        top = top[:-1] if top.endswith(os.sep) else top[:-2]   # "shadow/." names the link itself
    top = top or os.sep
    if project is not None and os.path.islink(top):
        real, proj = os.path.realpath(top), os.path.realpath(project)
        if not os.path.isdir(top) or _under_or_at(real, proj) or _under_or_at(proj, real):
            os.unlink(top)
    os.makedirs(top, exist_ok=True)
    d = top
    for part in rel_dir.split(os.sep):
        if part in ("", "."):
            continue
        d = os.path.join(d, part)
        if os.path.islink(d) or (os.path.lexists(d) and not os.path.isdir(d)):
            os.unlink(d)
        os.makedirs(d, exist_ok=True)


def _under_or_at(path: str, top: str) -> bool:
    return path == top or path.startswith(top.rstrip(os.sep) + os.sep)


@stages.span(stages.SPLIT)    # a contextmanager also decorates (one span per call)
def emit_tree_split(prep: TreeSplitPrep, shadow_dir: Optional[str] = None,
                    comments: bool = True, disable=None,
                    cancel_check=None) -> TreeSplitResult:
    """Emit one disable variant of a prepared tree split. Not thread-safe: emit serially."""
    notes = list(prep.base_notes)
    disabled = frozenset(disable or ())      # the verifier's, for the splice (see split_source)
    disable = set(disabled) | prep.jump_guard
    reverted, reverted_sha = _reverted_statements(prep, disable)
    files_out: List[TreeFile] = []
    all_parts: List[Part] = []
    ctr = 0        # one temp counter across files (globally unique names)
    sub_idx = 0
    # Focus blanking applies to every emit of this prep, so every cubin compared within one
    # build carries the same kernels.
    dead_all = prep.dead_by_file if prep.focus_prune else {}
    for fp in prep.proj_files:
        src = prep.srcs[fp]
        orig_txt = src.decode("utf-8")      # prepare_tree_split refused a file that is not UTF-8
        ftargets = prep.targets_by_file[fp]
        dead = dead_all.get(fp)
        tr_ = tk_ = sk_ = 0
        out_bytes, out_txt, lmap, xforms = src, orig_txt, None, []
        if ftargets:
            spf = Splitter(src, fp, prefix=prep.prefix,
                           split_store_index=prep.split_store_index,
                           split_builtin_reads=prep.split_builtin_reads,
                           escaped_locals=prep.escaped_locals,
                           macro_uses=(lambda f=fp: prep.macro_uses(f)),
                           lay_out_asm=fp not in line_sensitive_files(prep))
            spf._ctr = ctr
            n0 = len(notes)
            spf.notes = notes
            xforms, tr_, tk_, sk_ = _apply_xforms(spf, ftargets, disable,
                                                  prep.err_by_file[fp],
                                                  cache=prep.xf_cache,
                                                  cancel_check=cancel_check)
            prep.target_classes.update((xf.target, xf.classes) for xf in xforms
                                       if not xf.atomic and xf.target >= 0)
            notes[n0:] = [f"{prep.rel[fp]}: {n}" for n in notes[n0:]]
            ctr = spf._ctr
        if ftargets or dead:
            # no targets but kernels to blank is the same splice with no transforms
            out_bytes, parts, sub_idx, lmap = _splice_file(
                src, xforms, comments, False, sub_idx, prep.rel[fp],
                prep.prefix, dead_ranges=dead, disabled=disabled)
            all_parts += parts
            out_txt = out_bytes.decode("utf-8")       # prepare_tree_split refused one not UTF-8
        files_out.append(TreeFile(path=prep.rel[fp], abs_path=fp,
                                  orig_src=orig_txt,
                                  output_src=out_txt, stmts_transformed=tr_,
                                  stmts_tracked=tk_, stmts_skipped=sk_,
                                  line_map=lmap))
        if shadow_dir:
            dst = os.path.join(shadow_dir, prep.rel[fp])
            real_dirs(shadow_dir, os.path.dirname(prep.rel[fp]), prep.root)
            # a link a proof mirrored here names a file outside the tree (verify._apply_mirrors),
            # and a file under a top link real_dirs keeps may be a hard link into the project, so
            # the split replaces what is there and never writes through it
            if os.path.lexists(dst):
                os.unlink(dst)
            with open(dst, "wb") as f:
                f.write(out_bytes)
    tfmap: List[str] = [""] * prep.num_targets
    for fp, lst in prep.targets_by_file.items():
        for gi, _t, _n in lst:
            tfmap[gi] = prep.rel[fp]
    _drop_top_children(prep._tu)         # ~10^5 wrappers, rebuilt on demand
    return TreeSplitResult(
        main_path=prep.main_path, project_root=prep.root, shadow_dir=shadow_dir,
        files=files_out, parts=all_parts, notes=notes, num_targets=prep.num_targets,
        stmts_transformed=sum(f.stmts_transformed for f in files_out),
        stmts_skipped=sum(f.stmts_skipped for f in files_out),
        stmts_tracked=sum(f.stmts_tracked for f in files_out), parse_mode=prep.parse_mode,
        targets_file=tfmap, reverted=reverted, reverted_sha256=reverted_sha,
        target_classes=dict(prep.target_classes))


def _reverted_statements(prep: TreeSplitPrep, disable: set) -> Tuple[List[dict], Dict[str, str]]:
    """Every statement kept whole, guards included (a jump guard depends on preprocessor
    context the trace's own parse of a header may not share), by position-free key, and
    the sha256 of each file those keys index."""
    reverted: List[dict] = []
    reverted_sha: Dict[str, str] = {}
    for fp in prep.proj_files:
        ft = prep.targets_by_file[fp]
        if not any(gi in disable for gi, _t, _n in ft):
            continue
        reverted_sha[prep.rel[fp]] = hashlib.sha256(prep.srcs[fp]).hexdigest()
        for (gi, _t, _n), (s, e, occ) in zip(ft, statement_keys(n for _g, _t2, n in ft)):
            if gi in disable:
                reverted.append({"file": prep.rel[fp], "start": s, "end": e, "occ": occ})
    return reverted, reverted_sha

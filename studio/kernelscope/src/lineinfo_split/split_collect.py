"""Finding split targets: the TU walk, include pruning, device-function and inline-helper
predicates, macro and constexpr guards, launch detection."""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import re
from typing import List, Optional, Tuple

import clang.cindex as C

from . import clang_setup, cuda_shim
from .split_nodes import (_COMPOUND_ASSIGN_OPS, _children, _for_header, _kind_is_expression,
    _kind_is_statement, _lex_file, constexpr_macro_probe, _realpath_cached, _tokens_between,
    _unwrap, safe_kind)
from .split_xform import Splitter, strip_comments

# These memos hang cursors on the TU; registered so parse_cached drops them, else they pin
# every cached TU and every edit pays a cold parse. The file lex (split_nodes._lex_file) holds
# only bytes and offsets, and goes with them.
for _attr in ("_lis_macro_uses", "_lis_top_children", "_lis_macro_files", "_lis_file_lex",
              "_lis_pp_scan"):
    clang_setup.register_tu_cache_attr(_attr)


def _tu_top_children(tu) -> list:
    try:
        return tu._lis_top_children
    except AttributeError:
        pass
    try:
        kids = clang_setup.fast_children(tu.cursor)
    except Exception:
        # test fakes are not real libclang cursors
        kids = list(tu.cursor.get_children())
    if clang_setup.tu_is_local(tu):
        kids = [c for c in kids if not _instantiated_at_top(c)]
    with contextlib.suppress(Exception):
        tu._lis_top_children = kids
    return kids


_TU_ID = C.CursorKind.TRANSLATION_UNIT.value
_FIRST_PP_ID = C.CursorKind.PREPROCESSING_DIRECTIVE.value
_LAST_PP_ID = C.CursorKind.INCLUSION_DIRECTIVE.value
_INSTANTIABLE_IDS = frozenset(k.value for k in (
    C.CursorKind.FUNCTION_DECL, C.CursorKind.CXX_METHOD, C.CursorKind.CONSTRUCTOR,
    C.CursorKind.DESTRUCTOR, C.CursorKind.CONVERSION_FUNCTION))


def _instantiated_at_top(c) -> bool:
    """Is ``c``, a top-level cursor of a unit of clang_setup.get_local_index, one that a full
    unit's list does not have? That list is the translation unit's own declarations; the local one
    is what the parser handed on, which adds every function template instantiation (clang passes
    each instantiated definition on as a top-level declaration). An instantiation is lexically
    inside a class or namespace, or it is located where its template's pattern is: the same
    expansion and spelling location as the template or the template's definition, which an
    explicit specialization, written apart, never shares."""
    k = c._kind_id
    if _FIRST_PP_ID <= k <= _LAST_PP_ID:
        return False
    lib = C.conf.lib
    parent = lib.clang_getCursorLexicalParent(c)       # None for a null cursor
    if parent is not None and parent._kind_id != _TU_ID:
        return True
    if k not in _INSTANTIABLE_IDS:
        return False
    t = lib.clang_getSpecializedCursorTemplate(c)
    if t is None:
        return False
    loc = lib.clang_getCursorLocation(c)
    if lib.clang_equalLocations(loc, lib.clang_getCursorLocation(t)):
        return True
    d = lib.clang_getCursorDefinition(t)
    return d is not None and bool(lib.clang_equalLocations(loc, lib.clang_getCursorLocation(d)))


def _drop_top_children(tu) -> None:
    """Release the materialized top-level list; the next consumer rebuilds it."""
    with contextlib.suppress(Exception):
        del tu._lis_top_children


# TU-level kinds that cannot contain project functions, pruned before materializing cursors.
_PP_CURSOR_KINDS = frozenset((
    "MACRO_DEFINITION", "MACRO_INSTANTIATION", "INCLUSION_DIRECTIVE",
    "PREPROCESSING_DIRECTIVE",
))


# File-pointer equality proves a hit; inequality still falls back to name comparison.
def _loc_file_key(loc):
    """``(key, obj)``: the CXFile pointer of an expansion location as an int, and the ctypes
    object; ``(None, None)`` without a file."""
    f = C.c_object_p()
    C.conf.lib.clang_getInstantiationLocation(loc, ctypes.byref(f), None, None, None)
    return (ctypes.cast(f, ctypes.c_void_p).value, f) if f else (None, None)


def _cursor_file_key(cur: "C.Cursor"):
    return _loc_file_key(C.conf.lib.clang_getCursorLocation(cur))


# libclang's clang_getFileContents, which the bindings do not declare; typed on first use
_FILE_CONTENTS: list = []


def _file_buffer(tu, fobj) -> Optional[bytes]:
    """The bytes libclang parsed for ``fobj`` (its first entry in ``tu``), or None."""
    if not _FILE_CONTENTS:
        fn = getattr(C.conf.lib, "clang_getFileContents", None)
        if fn is not None:
            fn.argtypes = [C.TranslationUnit, C.c_object_p, ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.c_void_p
        _FILE_CONTENTS.append(fn)
    fn = _FILE_CONTENTS[0]
    if fn is None or not fobj:
        return None
    size = ctypes.c_size_t()
    ptr = fn(tu, fobj, ctypes.byref(size))
    return ctypes.string_at(ptr, size.value) if ptr else None


def _include_graph(tu, rp_cache: dict):
    includers: dict[str, List[str]] = {}      # included file -> [its includers]
    entries: dict[str, int] = {}              # included file -> times entered
    for inc, src in clang_setup.tu_includes(tu):
        try:
            inc = _realpath_cached(clang_setup.tu_include_name(inc), rp_cache)
            src = (_realpath_cached(clang_setup.tu_include_name(src), rp_cache)
                   if src is not None else None)
        except Exception:
            continue
        entries[inc] = entries.get(inc, 0) + 1
        if src is not None:
            includers.setdefault(inc, []).append(src)
    return includers, entries


def _multiply_included(entries: dict[str, int]) -> set:
    return {f for f, n in entries.items() if n > 1}


def _includers_up(includers: dict[str, List[str]], in_scope) -> set:
    """Transitive closure UPWARD from our files through ``includers``."""
    tainted: set = set()
    frontier: List[str] = [s for inc, srcs in includers.items() if in_scope(inc) for s in srcs]
    while frontier:
        f = frontier.pop()
        if f in tainted:
            continue
        tainted.add(f)
        frontier.extend(includers.get(f, ()))
    return tainted


def _includers_of_our_files(tu, in_scope, rp_cache: dict) -> set:
    return _includers_up(_include_graph(tu, rp_cache)[0], in_scope)


def walk_in_files(tu, in_scope, rp_cache: Optional[dict] = None, on_top=None):
    """The in-scope subsequence of the TU preorder. Only subtrees proven wholly foreign are
    pruned: a lexical parent's file alone cannot exclude definitions from project headers.
    ``on_top(top)`` hears each walked top-level cursor before its subtree."""
    if rp_cache is None:
        rp_cache = {}
    # walked whatever their file: includers of our files, and files entered more than once
    includers, entries = _include_graph(tu, rp_cache)
    tainted = _includers_up(includers, in_scope) | _multiply_included(entries)
    fkeys: dict = {}                   # file key -> (realpath, keep)
    local = clang_setup.tu_is_local(tu)
    for top in _tu_top_children(tu):
        if safe_kind(top) in _PP_CURSOR_KINDS:
            continue
        try:
            skip = _subtree_is_foreign(top, in_scope, rp_cache, tainted, fkeys)
        except Exception:
            skip = False
        if not skip:
            if on_top is not None:
                on_top(top)
            if (local and top._kind_id == _UNEXPOSED_DECL_ID
                    and _may_define_a_class(tu, top, in_scope, rp_cache)):
                raise NeedFullIndex("a variable template that may define a class")
            yield from clang_setup.fast_walk_preorder(top)


_UNEXPOSED_DECL_ID = C.CursorKind.UNEXPOSED_DECL.value
_MACRO_INSTANTIATION_ID = C.CursorKind.MACRO_INSTANTIATION.value
_TEMPLATE_PARAMETER_LEADS = frozenset(("<", ",", ">"))


def _may_define_a_class(tu, top, in_scope, rp_cache: dict) -> bool:
    """Could ``top``, an UNEXPOSED_DECL (libclang's kind for a variable template) of a unit of
    clang_setup.get_local_index, bring a class into its initializer, and so a member function in
    a project file? Only a class can bring a function definition into an initializer (a lambda's
    body is no function cursor). A declaration without a name (a stray ';', whose extent can run
    on through its header) says no. A directive inside the declaration (an #include) says yes
    wherever the template is. In a project file a class key other than a template parameter's
    says yes too, and so does a macro whose definition lies outside the toolkit PCH, whose
    expansion the tokens do not show; elsewhere the template's own tokens are no project's."""
    if not top.spelling:
        return False
    f = top.location.file
    try:
        ours = f is None or in_scope(_realpath_cached(f.name, rp_cache))
    except Exception:
        ours = True
    facts = clang_setup.tu_pch_facts(tu)
    pch_files = facts.files if facts is not None else frozenset()
    prev = None
    for tok in top.get_tokens():
        s = tok.spelling
        if s in ("#", "%:"):
            return True
        if not ours:
            continue
        if s in ("struct", "union") or (s == "class" and prev not in _TEMPLATE_PARAMETER_LEADS):
            return True
        prev = s
        if tok.kind != C.TokenKind.IDENTIFIER:
            continue
        cur = C.Cursor.from_location(tu, tok.location)
        if cur is None or cur._kind_id != _MACRO_INSTANTIATION_ID:
            continue
        try:
            f = cur.referenced.location.file
            if f is not None and os.path.realpath(f.name) in pch_files:
                continue
        except Exception:
            pass
        return True
    return False


class NeedFullIndex(Exception):
    """A unit of clang_setup.get_local_index cannot stand in for a full one here. A full unit also
    lists each implicit specialization of a variable template declared outside any namespace
    (libclang shows the template and its specializations as UNEXPOSED_DECL, and a namespace lists
    its own in both units), and the walk of one meets the instantiated copy of a member function
    of a class its initializer defines (in a lambda, say). The local unit lists only the template,
    whose own subtree libclang leaves unvisited, so a template that may define a class
    (_may_define_a_class) sends the build to the full index.

    ``this_build``: the cause may be gone by the next build (the toolkit PCH changed under this
    one), so only this build takes the full index; any other cause keeps the main file there."""

    def __init__(self, *args, this_build: bool = False):
        super().__init__(*args)
        self.this_build = this_build


def _subtree_is_foreign(top: "C.Cursor", in_scope, rp_cache: dict, tainted: set,
                        fkeys: dict) -> bool:
    """Does ``top``'s whole subtree provably hold none of our code? ``fkeys`` memoizes each
    file key's (realpath, keep)."""
    k, fobj = _cursor_file_key(top)
    if k is None:
        return False
    hit = fkeys.get(k)
    if hit is None:
        rp = _realpath_cached(C.File(fobj).name, rp_cache)
        hit = fkeys[k] = (rp, bool(in_scope(rp) or rp in tainted))
    rp, keep = hit
    if keep:
        return False
    rng = C.conf.lib.clang_getCursorExtent(top)
    (ks, sobj), (ke, eobj) = (_loc_file_key(C.conf.lib.clang_getRangeStart(rng)),
                              _loc_file_key(C.conf.lib.clang_getRangeEnd(rng)))
    if ks is None or ke is None:
        return False
    return (ks == k and ke == k) or (_realpath_cached(C.File(sobj).name, rp_cache) == rp
                                     and _realpath_cached(C.File(eobj).name, rp_cache) == rp)


def _has_attr(cur: "C.Cursor", shim_marks, attr_kinds) -> bool:
    """A child attribute of one of ``attr_kinds`` (cuda parse) or a shim annotation in
    ``shim_marks``."""
    for ch in cur.get_children():
        k = safe_kind(ch)
        if k in attr_kinds or (k == "ANNOTATE_ATTR" and ch.spelling in shim_marks):
            return True
    return False


def is_device_fn(cur: "C.Cursor") -> bool:
    """__global__ or __device__, in either parse mode."""
    return _has_attr(cur, ("__lis_cuda__", "__lis_global__"), ("CUDAGLOBAL_ATTR", "CUDADEVICE_ATTR"))


def is_global_fn(cur: "C.Cursor") -> bool:
    """__global__ entry functions only."""
    return _has_attr(cur, ("__lis_global__",), ("CUDAGLOBAL_ATTR",))


# marked_inline_helper's token scan by (lex_key, the scanned bytes): what clang's raw lexer makes
# of a function's head depends on those bytes and the language options alone
_INLINE_SCAN: dict = {}
_INLINE_SCAN_MAX = 16384
# what clang reads as a line splice: a backslash, optional horizontal whitespace, then a newline
# (CR LF and LF CR each count as one)
_NEWLINE = rb"(?:\r\n|\n\r|\r|\n)"
_SPLICE = rb"\\[ \t\f\v]*" + _NEWLINE
_SPLICE_RE = re.compile(_SPLICE)


def marked_inline_helper(cur: "C.Cursor", body: "C.Cursor", src: bytes) -> bool:
    """A device-only helper whose declaration specifiers carry ``__forceinline__`` or an
    ``always_inline`` attribute; body or call-site spellings cannot promise inlining."""
    try:
        if not is_device_fn(cur) or is_global_fn(cur):
            return False
        s = cur.extent.start.offset
        # Only up to the function's own name: a parameter named `always_inline` is an
        # identifier like any other.
        e = cur.location.offset
        if not (0 <= s < e <= body.extent.start.offset <= len(src)):
            return False
        memo_key = None
        lk = clang_setup.lex_key(cur.translation_unit)
        if lk is not None and _same_expansion_file(cur):
            # the scan lexes src[s:e] (the head ends where the name starts, so no token crosses
            # it); a token spells only those bytes, joined across line splices. Any other
            # backslash (a universal character name in an identifier spells a letter) or a
            # trigraph leaves the answer to the scan.
            head = src[s:e]
            flat = _SPLICE_RE.sub(b"", head) if b"\\" in head else head
            if b"??" not in head and b"\\" not in flat and b"__forceinline__" not in flat \
                    and b"always_inline" not in flat:
                return False
            memo_key = (lk, head)
            hit = _INLINE_SCAN.get(memo_key)
            if hit is not None:
                return hit
        found = _inline_marker_in_head(cur, s, e)
        if memo_key is not None:
            if len(_INLINE_SCAN) >= _INLINE_SCAN_MAX:
                _INLINE_SCAN.clear()
            _INLINE_SCAN[memo_key] = found
        return found
    except Exception:
        return False


def _same_expansion_file(cur: "C.Cursor") -> bool:
    """Do ``cur``'s extent start and its location expand in the same file? Then the bytes the
    head scan lexes are the bytes of the file the caller's ``src`` is."""
    lib = C.conf.lib
    a = _loc_file_key(lib.clang_getRangeStart(lib.clang_getCursorExtent(cur)))[0]
    return a is not None and a == _cursor_file_key(cur)[0]


def _inline_marker_in_head(cur: "C.Cursor", s: int, e: int) -> bool:
    """The token scan of ``[s, e)`` for ``__forceinline__`` or an ``always_inline`` attribute."""
    if True:
        attr = ""        # "gnu" inside __attribute__((...)), "cxx" inside [[...]]
        depth = 0
        prev = ""
        for t in _tokens_between(cur.translation_unit, cur.extent.start.file, s, e):
            sp = t.spelling
            if attr:
                # An attribute sequence also ends; latching would read a type merely named
                # `always_inline` as a marker. depth <= 0 also covers a bare `__attribute__`.
                op, cl = ("(", ")") if attr == "gnu" else ("[", "]")
                depth += (sp == op) - (sp == cl)
                if depth <= 0:
                    attr, depth = "", 0
            elif sp == "__attribute__":
                attr, depth = "gnu", 0
            elif sp == "[" and prev == "[":
                attr, depth = "cxx", 2     # both `[` already consumed
            if t.kind in (C.TokenKind.IDENTIFIER, C.TokenKind.KEYWORD):
                if sp == "__forceinline__":
                    return True
                if sp == "always_inline" and attr:
                    return True        # outside an attribute it is just a name
            prev = sp
        return False


def _helper_probe(src: bytes, path: str, prefix: str, targets,
                  split_store_index: bool, split_builtin_reads: bool,
                  escaped_locals, macro_uses=None) -> Tuple[int, int, bool]:
    """``(own, fwd, probed_any)``: temps the split of ``targets`` would mint that compute at
    their own level vs merely forward a value (Part.fwd), and whether any transform was built."""
    probe = Splitter(src, path, prefix=prefix,
                     split_store_index=split_store_index,
                     split_builtin_reads=split_builtin_reads,
                     escaped_locals=escaped_locals,
                     macro_uses=macro_uses)
    own = fwd = 0
    probed_any = False
    for tag, node in targets:
        try:
            xf = probe.make_xform(tag, node, hoist=True)
        except Exception:                     # not evidence either way
            continue
        probed_any = True
        if xf is None or xf.atomic:
            continue
        temps = [em.part.fwd for em in xf.emits if em.part is not None and em.part.temp]
        fwd += sum(temps)
        own += len(temps) - sum(temps)
    return own, fwd, probed_any


def _identifier_use_offsets(tu, f, src: bytes) -> dict[str, List[int]]:
    try:
        uses = _lex_file(tu, f, src).uses
    except Exception:
        return {}
    return {k: list(v) for k, v in uses.items()} if uses is not None else {}


def _helper_unnamed(name: str, name_key, uses: dict[str, list]) -> bool:
    """No device code but the helper's own definition names it: the compiler never emits it."""
    return name.isidentifier() and not any(o != name_key for o in uses.get(name, ()))


def _enter_inline_helper(name: str, name_key, uses: dict[str, list],
                         probe_fn) -> Tuple[bool, str]:
    """``(enter, reason)`` for one explicitly inlined device helper. Forward-only temps do not
    prove it computes anything."""
    if _helper_unnamed(name, name_key, uses):
        return False, ("nothing in this project's device code names it, so "
                       "the compiler never emits it")
    own, fwd, probed_any = probe_fn()
    if not probed_any:
        return False, ("its statements could not be transformed even "
                       "speculatively, so there is no evidence to enter on")
    if not own and not fwd:
        return False, "it has no sub-expression to split"
    if not own:
        return False, ("every sub-expression the split would emit (%d) is a "
                       "whole call or a no-op hoist, whose SASS attributes to "
                       "the callee's own lines" % fwd)
    return True, ("it computes %d sub-expression(s) at its own level, so its "
                  "lines are where that SASS reports" % own)


_CONTROL_KINDS = {
    "IF_STMT", "FOR_STMT", "CXX_FOR_RANGE_STMT", "WHILE_STMT", "DO_STMT",
    "SWITCH_STMT", "CASE_STMT", "DEFAULT_STMT", "COMPOUND_STMT", "LABEL_STMT",
}


def _walk_collect(node: "C.Cursor", src: bytes, targets: List[Tuple[str, "C.Cursor"]],
                  hoist_ok: bool = False):
    """Collect target statements, including control-flow headers."""
    k = safe_kind(node)
    ch = _children(node)
    if k == "COMPOUND_STMT":
        for c in ch:
            if not safe_kind(c):
                # unknown kind (bindings older than libclang): tracked, never dropped
                targets.append(("opaque", c))
                continue
            tag = _classify(c, src)
            if tag:
                targets.append((tag, c))
            else:
                _walk_collect(c, src, targets, hoist_ok=True)
        return
    if k == "IF_STMT":
        cond = ch[0] if (len(ch) >= 2 and _kind_is_expression(ch[0])) else None
        if cond is not None and not _cond_extent_sane(node, cond):
            cond = None                    # macro-collapsed
        heads_elseif_chain = len(ch) == 3 and safe_kind(ch[2]) == "IF_STMT"
        if cond is not None:
            cond._lis_if_start = node.extent.start.offset
            if _specifier_before(node, cond, src, rb"\bconstexpr\b", None):
                # `if constexpr (C)`: hoisting would make the branch a runtime one, and a
                # probe is not a constant expression. The mark tells make_xform.
                cond._lis_const_ctx = True
                targets.append(("cond", cond))
            elif hoist_ok and not heads_elseif_chain:
                targets.append(("ifhoist", node))
            else:
                targets.append(("cond", cond))
        for c in ch[1:]:
            _collect_body(c, src, targets, node)
        return
    if k == "WHILE_STMT":
        if len(ch) >= 2 and _kind_is_expression(ch[0]) and _cond_extent_sane(node, ch[0]):
            targets.append(("whilecond", ch[0]))
        if ch:
            _collect_body(ch[-1], src, targets, node)
        return
    if k == "DO_STMT":
        if len(ch) >= 2 and _kind_is_expression(ch[-1]) and _cond_extent_sane(node, ch[-1]):
            targets.append(("cond", ch[-1]))
        if len(ch) >= 2:
            _collect_body(ch[0], src, targets, node)
        elif ch:
            _walk_collect(ch[0], src, targets)
        return
    if k == "FOR_STMT":
        init, cond, incr = _for_header(node)
        if cond is not None and not _cond_extent_sane(node, cond):
            cond = None
        if init is not None:
            if not hoist_ok:
                # the init's temps would land outside the brace-less outer body (`for (..)
                # for (int i = a[0] * 2; ..)`): track it in place, as ifhoist does
                node._lis_no_hoist = True
            targets.append(("forinit", node))
        if cond is not None:
            targets.append(("forcond", cond))
        if incr is not None:
            # libclang statements have no parent link: ride the cursor so make_xform sees
            # the same loop's condition (_cond_operand_covers)
            incr._lis_for_cond = cond
            targets.append(("forincr", incr))
        if ch:
            _collect_body(ch[-1], src, targets, node)
        return
    if k == "CXX_FOR_RANGE_STMT":
        for c in ch[:-1]:
            if _kind_is_statement(c) or safe_kind(c) in _CONTROL_KINDS:
                _walk_collect(c, src, targets)
        if ch:
            _collect_body(ch[-1], src, targets, node)
        return
    if k == "SWITCH_STMT":
        if len(ch) >= 2 and _kind_is_expression(ch[0]):
            targets.append(("cond", ch[0]))
        for c in ch[1:]:
            _walk_collect(c, src, targets)
        return
    for c in ch:
        if _kind_is_statement(c) or safe_kind(c) in _CONTROL_KINDS:
            _walk_collect(c, src, targets)


def _body_min_offset(head: "C.Cursor") -> Optional[int]:
    """Offset just past a control header (the closing ``)``, or ``do``), so a body can be
    told from a header clause: with an absent body (``for (...) ;``) the last child is a
    clause. None when tokens are unavailable."""
    try:
        if safe_kind(head) == "DO_STMT":
            return head.extent.start.offset + len("do")
        depth = 0
        for tok in head.get_tokens():
            if tok.spelling == "(":
                depth += 1
            elif tok.spelling == ")":
                depth -= 1
                if depth == 0:
                    return tok.extent.end.offset
    except Exception:
        return None
    return None


def _collect_body(stmt: "C.Cursor", src: bytes,
                  targets: List[Tuple[str, "C.Cursor"]],
                  head: "C.Cursor") -> None:
    """Collect a brace-less single-statement body (``if (c) y[i] = v;``)."""
    k = safe_kind(stmt)
    if k and k not in _CONTROL_KINDS:
        mo = _body_min_offset(head)
        if mo is not None and stmt.extent.start.offset >= mo:
            tag = _classify(stmt, src)
            if tag:
                stmt._lis_wrap = True
                targets.append((tag, stmt))
                return
    _walk_collect(stmt, src, targets)


def _jump_bypass_positions(body: "C.Cursor", targets) -> set:
    """Targets whose temp declarations a goto or switch case could jump past; they stay
    verbatim so the emitted C++ stays valid."""
    kinds = [(safe_kind(c), c) for c in body.walk_preorder()]
    labels = [c.extent.start.offset for k, c in kinds if k == "LABEL_STMT"]
    ranges = [(0, max(labels))] if labels and any(k == "GOTO_STMT" for k, _c in kinds) else []
    for sw in (c for k, c in kinds if k == "SWITCH_STMT"):
        cases = [c.extent.start.offset for c in sw.walk_preorder()
                 if safe_kind(c) in ("CASE_STMT", "DEFAULT_STMT")]
        if cases:
            ranges.append((sw.extent.start.offset, max(cases)))
    # a wrapped body's temps are brace-scoped
    return {i for i, (_tag, node) in enumerate(targets) if not getattr(node, "_lis_wrap", False)
            and any(lo <= node.extent.start.offset < hi for lo, hi in ranges)}


def _classify(node: "C.Cursor", src: str) -> Optional[str]:
    k = safe_kind(node)
    if k == "DECL_STMT":
        return "decl"
    if k == "RETURN_STMT":
        return "return"
    if k in ("ASM_STMT", "GCC_ASM_STMT"):
        # inline PTX: the statement is a Part and its register inputs split like call args
        return "asm"
    if k in ("BREAK_STMT", "CONTINUE_STMT", "GOTO_STMT"):
        return "flow"
    # expression statements arrive wrapped (UNEXPOSED_EXPR around an operator call)
    if _kind_is_expression(node):
        un = _unwrap(node)
        if safe_kind(un):
            node = un
            k = safe_kind(node)
    if k == "COMPOUND_ASSIGNMENT_OPERATOR":
        return "compound"
    if k == "CALL_EXPR":
        # A record-typed `packed_out[k] = expr` (llm.c Packed128) parses as an operator=
        # call, and inside a template `acc[t] += v * xv` does too: classify by the token.
        op = _gap_text(sorted((c for c in node.get_children() if _kind_is_expression(c)),
                              key=lambda c: c.extent.start.offset), src)
        if op == "=":
            return "assign"
        return "compound" if op in _COMPOUND_ASSIGN_OPS else "call"
    if k == "BINARY_OPERATOR":
        return "assign" if _gap_text(list(node.get_children()), src) == "=" else "exprstmt"
    if _kind_is_expression(node):
        return "exprstmt"
    return None


def _gap_text(ch: list, src: bytes) -> str:
    """The stripped source between the first and the last of ``ch`` (a two-operand node's
    operator), "" when there is none."""
    if len(ch) < 2:
        return ""
    lo, hi = ch[0].extent.end.offset, ch[-1].extent.start.offset
    return src[lo:hi].decode("utf-8", "replace").strip() if lo < hi else ""


def _pick_prefix(src_text: str) -> str:
    """A short temp-name prefix no ``<prefix><digits>`` identifier in the source uses. A word
    in a comment does not count; one in a literal does (the program's data is never renamed)."""
    words = set(re.findall(r"[A-Za-z_]\w*", strip_comments(src_text)))
    for p in ("t", "tmp", "r", "s", "v", "_t", "_ls"):
        if not any(re.fullmatch(p + r"\d+", w) for w in words):
            return p
    return "_lis"


def _macro_constexpr_probe(tu, abspath: str, rp_cache: Optional[dict], src: Optional[bytes]):
    """``probe(a, b)``: does a macro used in ``[a, b)`` expand to constexpr/consteval?"""
    return constexpr_macro_probe(lambda: _macro_use_ranges(tu, abspath, rp_cache, src))


def _is_constexpr_fn(fn: "C.Cursor", body: "C.Cursor", src: bytes, macro_cx=None) -> bool:
    """``fn`` declared ``constexpr`` / ``consteval``, directly or via a macro."""
    return _specifier_before(fn, body, src, rb"\b(?:constexpr|consteval)\b", macro_cx)


def _specifier_before(head: "C.Cursor", tail: "C.Cursor", src: bytes, pattern: bytes,
                      macro_cx) -> bool:
    """``pattern`` in the source from ``head``'s start to ``tail``'s, or a macro used there
    that expands to constexpr (`#define DEVICE_CX __device__ constexpr`)."""
    try:
        a, b = head.extent.start.offset, tail.extent.start.offset
    except Exception:
        return False
    if not (0 <= a < b <= len(src)):
        return False
    return re.search(pattern, src[a:b]) is not None or bool(macro_cx and macro_cx(a, b))


# Comparing kind ids skips building a CursorKind per cursor on a ~10k-cursor walk.
_MACRO_INST_ID = C.CursorKind.MACRO_INSTANTIATION.value
_INCLUSION_ID = C.CursorKind.INCLUSION_DIRECTIVE.value


def _pp_scan(tu) -> tuple:
    """``(macro expansion cursors, included file names, the names the main file's own
    directives include, the main file's own inclusion directive cursors, every other inclusion
    directive cursor with the count of the main file's before it)`` at the TU's top level, in
    order, from one pass per parse. The names come from the preprocessing record's inclusion
    directives, which also name a guarded header each time it is skipped; None stands for a
    directive whose file cannot be read."""
    try:
        return tu._lis_pp_scan
    except AttributeError:
        pass
    macros: list = []
    # a local unit lists none of its toolkit PCH's cursors: its inclusion directives come first
    # in a full unit's list, and none is the main file's
    facts = clang_setup.tu_pch_facts(tu)
    names: list = list(facts.inclusions) if facts is not None else []
    from_main: list = []
    main_incs: list = []
    inner: list = []
    main = None
    is_main: dict = {}                   # file key -> is the main file
    for c in _tu_top_children(tu):
        try:
            k = c._kind_id
        except Exception:
            continue
        if k == _MACRO_INST_ID:
            macros.append(c)
        elif k == _INCLUSION_ID:
            try:
                name = c.get_included_file().name
            except Exception:
                name = None
            names.append(name)
            try:
                key, fobj = _cursor_file_key(c)
                hit = is_main.get(key)
                if hit is None:
                    if main is None:
                        main = os.path.realpath(tu.spelling)
                    # no file: the predefines buffer's -include, entered before the main file
                    hit = is_main[key] = (fobj is not None
                                          and os.path.realpath(C.File(fobj).name) == main)
                if hit:
                    main_incs.append(c)
                else:
                    inner.append((len(main_incs), c))
            except Exception:
                hit = True                   # unreadable: may be the main file's
            if hit:
                from_main.append(name)
    got = (macros, names, from_main, main_incs, inner)
    with contextlib.suppress(Exception):
        tu._lis_pp_scan = got
    return got


def _listing_complete(tu, rp_cache: dict) -> bool:
    """Does the inclusion listing hold every inclusion? Each of the main file's inclusion
    directives must have its entry (a directive that a guard skipped reads as missing, unless it
    comes after the preamble, where clang_setup.tu_list_as_full lists every directive)."""
    try:
        main = _realpath_cached(tu.spelling, rp_cache)
        listed: dict = {}
        for name, src in clang_setup.tu_includes(tu):
            if src is not None and _realpath_cached(clang_setup.tu_include_name(src),
                                                    rp_cache) == main:
                rp = _realpath_cached(clang_setup.tu_include_name(name), rp_cache)
                listed[rp] = listed.get(rp, 0) + 1
        for name in _pp_scan(tu)[2]:
            rp = _realpath_cached(name, rp_cache)        # None raises: incomplete
            if not listed.get(rp):
                return False
            listed[rp] -= 1
    except Exception:
        return False
    return True


def _macro_expansions(tu) -> list:
    """The TU's top-level macro expansion cursors, in order."""
    return _pp_scan(tu)[0]


def _group_macro_cursors(tu, cursors, rp_cache: dict, files: dict, paths: dict) -> None:
    """Append each macro expansion cursor in ``cursors`` to ``files[realpath of its expansion
    file]``, in order; ``paths`` memoizes each file key's realpath."""
    for c in cursors:
        try:
            # grouped by CXFile pointer: a toolkit TU has ~15k expansions in ~190 files
            key, fobj = _cursor_file_key(c)
            if key is None:
                continue
            rp = paths.get(key)
            if rp is None:
                rp = paths[key] = _realpath_cached(C.File(fobj).name, rp_cache)
            files.setdefault(rp, []).append(c)
        except Exception:
            continue


_SPLICES = rb"(?:" + _SPLICE + rb")*"
_HASH = rb"(?:#|%" + _SPLICES + rb":|\?" + _SPLICES + rb"\?" + _SPLICES + rb"=)"
_HEX = _SPLICES + rb"[0-9A-Fa-f]"
# What clang skips between a directive's `#` and its name: blanks, NUL bytes (ignored with a
# warning), Unicode whitespace (in UTF-8, or as a universal character name, itself splittable by
# splices), line splices and block comments. Any byte past ASCII counts as Unicode whitespace and
# any \u, \U, \u{...} or \N{...} escape as a blank: a superset, which costs only a missed
# shortcut. Each piece is matched once and never split again (an atomic group in a possessive
# repeat): a comment ends at its first */, and a run of comments has one reading, not
# exponentially many for the engine to try.
_PP_GAP = (rb"(?>[ \t\f\v\r\x00\x80-\xff]|" + _SPLICE + rb"|\\" + _SPLICES
           + rb"(?:u(?:" + _HEX * 4 + rb")|U(?:" + _HEX * 8 + rb")|[uUN]" + _SPLICES
           + rb"\{[^}]*\})|/" + _SPLICES + rb"\*.*?\*" + _SPLICES + rb"/)*+")
# A GNU line marker (`# 12 "f" 3`) can turn the rest of a file into a system header, and is the one
# way to do it that the end-of-file probe below cannot see; any `#` (or `%:`, `??=`, each across
# splices) then a digit, across any gap clang skips, counts as one.
_LINE_MARKER_RE = re.compile(_HASH + _PP_GAP + rb"[0-9]", re.S)
# a line splice, or one whose backslash a trigraph spells
_ANY_SPLICE_RE = re.compile(rb"(?:\\|\?\?/)[ \t\f\v]*" + _NEWLINE)


def _unspliced(buf: bytes) -> bytes:
    """``buf`` without its line splices, so that a spelling a splice breaks reads whole (one inside
    a raw string literal, which clang keeps, is removed too: that can only find more)."""
    return _ANY_SPLICE_RE.sub(b"", buf)


class _MacroFiles:
    """Macro expansion cursors grouped by the realpath of their expansion file, as
    ``files.get(realpath, ())``. Grouping costs a file lookup per expansion and a toolkit TU has
    ~15k of them, nearly all in system headers, while only project files are ever asked for. So
    the expansions whose location is in a system header (one cheap libclang call each) are
    grouped only when a file that may hold a system-header region is asked for; a file whose
    every location is outside one gets exactly the cursors the full grouping lists for it."""

    def __init__(self, tu, rp_cache: dict):
        self.tu, self.rp_cache = tu, rp_cache
        self.user: dict = {}
        self.system: list = []               # the expansions in system-header locations
        self.full: Optional[dict] = None
        self._paths: dict = {}
        self._outside_system: dict = {}      # realpath -> no location of it is a system header's
        location_of = C.conf.lib.clang_getCursorLocation
        in_system = C.conf.lib.clang_Location_isInSystemHeader
        user = []
        for c in _macro_expansions(tu):
            try:
                system = in_system(location_of(c))
            except Exception:
                system = False               # the full lookup decides, as it always did
            (self.system if system else user).append(c)
        _group_macro_cursors(tu, user, rp_cache, self.user, self._paths)
        if not self.system:
            self.full = self.user

    def get(self, abspath: str, default=()):
        if self.full is None and not self._no_system_region(abspath):
            # the order the full grouping keeps: every expansion, in TU order
            self.full = {}
            _group_macro_cursors(self.tu, _macro_expansions(self.tu), self.rp_cache, self.full, {})
        return (self.full if self.full is not None else self.user).get(abspath, default)

    def _no_system_region(self, abspath: str) -> bool:
        hit = self._outside_system.get(abspath)
        if hit is None:
            hit = self._outside_system[abspath] = self._check(abspath)
        return hit

    def _check(self, abspath: str) -> bool:
        """True only when no location of ``abspath`` in this TU is a system header's: it is
        entered once (the main file: never included), its entry starts outside a system header
        and still is at its end (``#pragma GCC system_header`` lasts to the end of the file),
        and it holds no line marker."""
        try:
            tu = self.tu
            lib = C.conf.lib
            main = _realpath_cached(tu.spelling, self.rp_cache)
            if not _listing_complete(tu, self.rp_cache):
                return False                 # an entry the listing leaves out could be this file's
            entries = 0
            for inc, _src in clang_setup.tu_includes(tu):
                # an inclusion whose name cannot be read could be one of this file's (raises)
                entries += _realpath_cached(clang_setup.tu_include_name(inc),
                                            self.rp_cache) == abspath
            if entries != (0 if abspath == main else 1):
                return False
            fobj = lib.clang_getFile(tu, abspath)
            buf = _file_buffer(tu, fobj)
            if buf is None or _LINE_MARKER_RE.search(buf):
                return False
            f = C.File(fobj)
            return not any(lib.clang_Location_isInSystemHeader(
                lib.clang_getLocationForOffset(tu, f, off)) for off in (0, len(buf)))
        except Exception:
            return False


def _macro_cursors_by_file(tu, rp_cache: dict):
    """Macro expansion cursors grouped by realpath (``.get(realpath, ())``), once per parse."""
    if hasattr(tu, "_lis_macro_files"):
        return tu._lis_macro_files
    files = _MacroFiles(tu, rp_cache)
    with contextlib.suppress(Exception):
        tu._lis_macro_files = files
    return files


def _macro_use_ranges(tu, abspath: str, rp_cache: Optional[dict] = None,
                      src: Optional[bytes] = None) -> dict:
    """``{"uses": {start: end}, "cursors": {start: cursor}}`` of the macro invocations in one
    file, cached on the TU (parse-cache eviction drops it)."""
    if tu is None:
        return {"uses": {}, "cursors": {}}
    key = (abspath, hashlib.sha1(src).hexdigest() if src is not None else None)
    try:
        memo = tu._lis_macro_uses
    except AttributeError:
        memo = {}
        try:
            tu._lis_macro_uses = memo
        except Exception:
            memo = None
    if memo is not None and key in memo:
        return memo[key]
    out: dict = {}
    cursors: dict = {}
    rp_cache = {} if rp_cache is None else rp_cache
    try:
        children = _macro_cursors_by_file(tu, rp_cache).get(abspath, ())
    except Exception:
        # empty, so a reader that only skips macros carries on; one that must see every macro reads `failed`
        return {"uses": out, "cursors": cursors, "failed": True}
    for c in children:
        try:
            e = c.extent
            a, b = e.start.offset, e.end.offset
        except Exception:
            continue
        if a < b and b > out.get(a, -1):
            out[a] = b
            cursors[a] = c
    index = {"uses": out, "cursors": cursors}
    if memo is not None:
        for old in list(memo):
            if old[0] == abspath:
                del memo[old]  # one revision per file; keep sibling headers
        memo[key] = index
    return index


def _cond_extent_sane(stmt: "C.Cursor", cond: "C.Cursor") -> bool:
    """False when the condition extent covers the whole statement: a statement collapsed out
    of a function-like macro, whose probe would wrap a statement ("expected an expression")."""
    se, ce = stmt.extent, cond.extent
    return not (ce.start.offset <= se.start.offset and se.end.offset <= ce.end.offset)


def _is_launch_diag(spelling: str, line: bytes) -> bool:
    """A kernel-launch (`k<<<g, b>>>(args)`) diagnostic artifact?"""
    return "cudaConfigureCall" in spelling or b"<<<" in line.split(b"//", 1)[0]


def _parse_args(arch, includes, defines, parse_mode):
    mode = clang_setup.resolve_parse_mode(parse_mode)
    args = (clang_setup.cuda_clang_args(arch, includes, defines)
            if mode == "cuda" else cuda_shim.clang_args(includes, arch, defines))
    return mode, args


def _project_diagnostics(tu, sources, resolve_file):
    """Bucket parse errors by project file; host launch syntax cannot gate device targets."""
    errors = {path: [] for path in sources}
    system = launches = 0
    for diagnostic in tu.diagnostics:
        if diagnostic.severity < C.Diagnostic.Error:
            continue
        loc = diagnostic.location
        path = resolve_file(loc.file)
        if path not in errors:
            system += 1
            continue
        source = sources[path]
        start = source.rfind(b"\n", 0, loc.offset) + 1
        end = source.find(b"\n", loc.offset)
        if _is_launch_diag(diagnostic.spelling,
                           source[start:end if end != -1 else len(source)]):
            launches += 1
        else:
            errors[path].append((loc.offset, diagnostic.spelling))
    return errors, system, launches


# Every way to start a kernel from device code: `<<<...>>>` and the dynamic-parallelism
# entry points. A detection table of names only (tests/test_no_bypass.py exempts it).
_LAUNCH_TOKENS = (b"<<<", b"cudaLaunchKernel", b"cudaLaunchKernelEx",
                  b"cudaLaunchCooperativeKernel", b"cuLaunchKernel",
                  b"cuLaunchKernelEx", b"cudaGraphAddKernelNode")


def _launch_tokens_in(text: bytes) -> List[str]:
    return [t.decode() for t in _LAUNCH_TOKENS if t in text]


# The continuation must be tried first, or `[^\n]` eats the backslash.
_DEFINE_RE = re.compile(rb"^[ \t]*#[ \t]*define[ \t]+(\w+)((?:\\\n|[^\n])*)",
                        re.M)


def _launch_macro_names(texts) -> List[bytes]:
    """Names of project macros whose replacement list can start a kernel."""
    out: List[bytes] = []
    for text in texts:
        for m in _DEFINE_RE.finditer(text):
            if m.group(1) not in out and \
                    any(t in m.group(2) for t in _LAUNCH_TOKENS):
                out.append(m.group(1))
    return out


def _launch_macro_matcher(names: List[bytes]):
    if not names:
        return None
    return re.compile(rb"\b(?:" + b"|".join(re.escape(n) for n in names) + rb")\b")

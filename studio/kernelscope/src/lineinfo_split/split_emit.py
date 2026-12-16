"""Emitting a split: the per-statement transform pass with its cache, probe materialization,
splicing transforms into the file and the output-to-original line maps."""
from __future__ import annotations

import bisect
import dataclasses
import hashlib
import pickle
import re
from typing import List, Optional, Tuple

import clang.cindex as C
from . import clang_setup
from .split_nodes import (OpaqueStatement, Part, _Probe, _StmtXform, watched_types)
from .split_xform import Splitter, names_inline_sass_glue, temp_re


# Per-target temp-name namespace width under an xform cache: cached names must be unique
# tree-wide before _renumber_temps renames every temp by first appearance.
_XF_NS = 10000


# The transform bank: the previous build's detached xforms (they never hold cursors), kept in the
# parse-cache store of the unit they came from (clang_setup.tu_store), so a build's bank always
# comes from a build with the same arguments.


def _xf_config_key(prep) -> tuple:
    # The escape analysis answers for the whole tree or not at all: one function anywhere that
    # it cannot read turns every order hoist on (Splitter._reorder_safe_local). Whether a file is
    # line-sensitive decides whether its asm statements are laid out (Splitter.lay_out_asm), and
    # an edit after a settled function can change it.
    return (prep.prefix, prep.parse_mode, prep.split_store_index,
            prep.split_builtin_reads, prep.split_inline_helpers,
            tuple(getattr(prep, "defines", ()) or ()), prep.escaped_locals is None,
            tuple(sorted(line_sensitive_files(prep))))


def line_sensitive_files(prep) -> frozenset:
    """The tree's files whose line numbers the split keeps (is_line_sensitive), read once per prep."""
    got = getattr(prep, "_line_sensitive_files", None)
    if got is None:
        got = frozenset(fp for fp in prep.proj_files if is_line_sensitive(prep.srcs[fp]))
        prep._line_sensitive_files = got
    return got


def _xf_store(prep) -> Optional[dict]:
    tu = getattr(prep, "_tu", None)
    return clang_setup.tu_store(tu) if tu is not None else None


def _xf_stmt_meta(prep, only=None):
    """{global target: (sig, start_off, start_line, start_col, line_prefix)}, for ``only`` when
    given."""
    metas = {}
    for fp, lst in prep.targets_by_file.items():
        src = prep.srcs[fp]
        newlines = None
        for gi, _t, nd in lst:
            if only is not None and gi not in only:
                continue
            if newlines is None:        # a count per target is quadratic
                newlines = [m.start() for m in re.finditer(b"\n", src)]
            s = nd.extent.start.offset
            e = nd.extent.end.offset
            ls = bisect.bisect_left(newlines, s) + 1
            bol = src.rfind(b"\n", 0, s) + 1
            # the full line prefix: what Splitter._indent_of reads, so the transposed indent
            # stays exact for mid-line statements
            metas[gi] = (hashlib.sha256(src[s:e]).hexdigest()[:16], s, ls, s - bol, src[bol:s])
    return metas


def harvest_xf_reuse(prep) -> None:
    """Bank this prep's xform entries, by (function record key, index in it, hoist), for the
    next build of the same unit. Entries with notes are skipped (their text embeds line
    numbers), and so are those that read a type a later part of the unit can still change."""
    store = _xf_store(prep)
    build = prep.xf_lineage[0]
    if store is None or build is None or not prep.xf_cache:
        return
    metas = _xf_stmt_meta(prep)
    bank: dict = {}
    for (gi, hoist), (xf, notes, blob, fragile, reads) in prep.xf_cache.items():
        key = prep.xf_keys.get(gi)
        if notes or fragile or xf is None or gi not in metas or key is None:
            continue
        sig, s, ls, col, ind = metas[gi]
        # banked pickled: seeding copies each entry, and a pickle load copies the way deepcopy
        # does (_cached_copy) at a fraction of its cost, on the edit's critical path
        blob = blob if blob is not None else pickle.dumps(xf, pickle.HIGHEST_PROTOCOL)
        bank[(key, hoist)] = (blob, sig, s, ls, col, ind, gi, reads)
    store["xf_bank"] = {"build": build, "config": _xf_config_key(prep), "entries": bank}


def seed_xf_cache(prep) -> int:
    """Pre-populate ``prep.xf_cache`` from the bank of the build whose records this build's
    collect reused (splitter._CollectReuse), for the targets of the functions before Φ it
    settled or derived the same record for again (_CollectReuse.answered_again); returns the
    count.

    Why that is sound: a settled function's AST is the previous build's (the same tokens up to Φ,
    the same files, the same arguments), so is every input make_xform reads besides it that this
    build could have changed: its expressions' types and the declarations they reference (fixed
    where the parser met them), the macro uses and
    masked text within it and before its declarations (bytes before Φ or in an unchanged
    header), and the build options and whether the tree-wide escape analysis answered at all
    (the config key). Two inputs are not the function's own. Whether a local escapes is the
    answer of the union of every function's escapes, and another function, or another occurrence
    of the same header, can change it: an xform banks the answers it read, and seeds only when
    this build gives each one again (Splitter.esc_reads). And what clang adds after Φ can still
    complete a record type it names; an xform that read one is never banked
    (split_nodes.watched_types). And a seeded xform primes no
    memo a later one could read differently: the record memos answer the same for every order
    of asking (split_nodes._record_value_copyable). Any other target misses the bank and is
    derived afresh."""
    store = _xf_store(prep)
    prev = prep.xf_lineage[1]
    got = store.get("xf_bank") if store is not None else None
    if (prev is None or not got or got["build"] != prev or got["config"] != _xf_config_key(prep)
            or not prep.xf_settled):
        return 0
    bank = got["entries"]
    esc = prep.escaped_locals
    metas = _xf_stmt_meta(prep, prep.xf_settled)
    seeded = 0
    for gi in sorted(prep.xf_settled):
        meta, key = metas.get(gi), prep.xf_keys.get(gi)
        if meta is None or key is None:
            continue
        for hoist in (True, False):
            entry = bank.get((key, hoist))
            if entry is None or (gi, hoist) in prep.xf_cache:
                continue
            # A settled function's statement stands where it stood, with the same number and
            # temp namespace, so anything else is not the statement banked: rebuild.
            if entry[1:7] != (*meta, gi):
                continue
            if entry[7] and (esc is None or any((k in esc) != was for k, was in entry[7])):
                continue
            # The transform stays in its bytes, which every use copies from (_cached_copy). The
            # answers it read go on with it, for the next build's bank.
            prep.xf_cache[(gi, hoist)] = (_IN_BLOB, (), entry[0], False, entry[7])
            seeded += 1
    return seeded


#: a seeded entry's transform: only its pickled bytes, which _cached_copy loads on use, so the
#: seed pays no load for a statement this build never asks for
_IN_BLOB = object()

#: the byte offsets a Part carries (shifted on reuse, made character offsets at the end)
_OFFSETS = ("start_off", "end_off", "op_start_off", "op_end_off")


# the reads the split search's classes count (one emitted line with two is class BI)
_BUILTIN_READ = re.compile(r"\b(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz]\b|\bwarpSize\b")

#: The rewrite classes the split search reads (docs/plans/architecture/atlas4-design/
#: split-search-proposal.md, section 1.2). Measured on the 30 (kernel, arch) pairs of a
#: corpus with per-statement verdicts: tier 1 holds 48 of 60 diverging statements, tier 2 holds 9
#: more, and the 3 left are one statement (a conversion the split moved) on three arches.
CLASS_SC = "SC"       # a short-circuit && or || lowered to nested ifs over a reassigned bool
CLASS_TERN = "TERN"   # a ternary hoisted into a temp or an if/else
CLASS_BI = "BI"       # two builtin reads (threadIdx.x and friends) in one statement's split
CLASS_PTR = "PTR"     # a temp of pointer type (address arithmetic made a value)
CLASS_IDX = "IDX"     # a temp used inside an array index
CLASS_COND = "COND"   # an if condition hoisted into a bool temp (the "ifhoist" target)
CLASS_NARROW = "NARROW"  # a temp narrower than 32 bits holding a load (the conversion moves off it)
TIER1 = frozenset({CLASS_SC, CLASS_TERN, CLASS_BI})
TIER2 = frozenset({CLASS_PTR, CLASS_IDX, CLASS_COND, CLASS_NARROW})
# the declared types narrower than a register: a load into such a temp is no longer fused with
# the conversion its consumer applied (an int8 dequant diverged on sm_100a and later)
_NARROW_TYPES = re.compile(r"^(?:const\s+)?(?:signed\s+char|unsigned\s+char|char|short|unsigned\s+short|"
                           r"u?int8_t|u?int16_t|__half|half|__nv_bfloat16|nv_bfloat16|__half_raw|bool)$")


def classify_xform(xf: Optional[_StmtXform]) -> Tuple[str, ...]:
    """The rewrite classes of one statement's transform, read off its emitted lines and their
    Parts: which of the five rewrites the split applied. A tracking-only transform has none."""
    if xf is None or xf.atomic:
        return ()
    sc = tern = bi = ptr = cond = narrow = False
    temps: List[str] = []
    builtin_reads = 0
    for em in xf.emits:
        p = em.part
        if p is not None:
            if p.op in ("&&", "||") and p.cond:
                sc = True
            elif p.op in ("?:", "?", ":"):
                tern = True
            elif p.op == "if" and p.cond:
                cond = True
            if p.temp:
                temps.append(p.temp)
                if p.dtype.rstrip().endswith("*") or re.search(
                        r"\*\s*" + re.escape(p.temp) + r"\s*=", em.code):
                    ptr = True
                if p.load and _NARROW_TYPES.match(p.dtype.strip()):
                    narrow = True
        # with split_builtin_reads each read is a temp of its own, on its own line, and the
        # statement's split still moves two of them: the count is over the whole statement
        builtin_reads += len(_BUILTIN_READ.findall(em.code))
    bi = builtin_reads >= 2
    idx = False
    if temps:
        inside = re.compile(r"\[[^\]]*\b(?:" + "|".join(map(re.escape, temps)) + r")\b[^\]]*\]")
        idx = any(inside.search(em.code) for em in xf.emits)
    out = []
    if sc:
        out.append(CLASS_SC)
    if tern:
        out.append(CLASS_TERN)
    if bi:
        out.append(CLASS_BI)
    if ptr:
        out.append(CLASS_PTR)
    if idx:
        out.append(CLASS_IDX)
    if cond:
        out.append(CLASS_COND)
    if narrow:
        out.append(CLASS_NARROW)
    return tuple(out)


def _build_xform(sp: Splitter, tag, node, hoist: bool):
    """The make_xform degrade ladder for one statement (what the xform cache memoizes): an
    opaque statement is tracked verbatim, any other failure skips it."""
    try:
        try:
            return sp.make_xform(tag, node, hoist=hoist)
        except OpaqueStatement as ex:
            sp.notes.append(f"line {node.extent.start.line}: {ex}; statement tracked verbatim")
            return sp.make_xform(tag, node, hoist=False)
    except Exception as ex:  # never emit broken code
        sp.notes.append(f"skip stmt at line {node.extent.start.line}: {type(ex).__name__}: {ex}")
        return None


def _apply_xforms(sp: Splitter, indexed_targets, disable, err_offsets,
                  cache: Optional[dict] = None, cancel_check=None, held=()):
    """Build the statement transforms for one file. ``held``: ``[start, end)`` byte ranges no
    transform may touch; a statement whose transform reaches into one stays as written, and a
    statement inside it may still be split."""
    xforms: List[_StmtXform] = []
    transformed = tracked = skipped = 0
    occupied: List[Tuple[int, int]] = []
    held = sorted(held)

    def clashes(a: int, b: int) -> bool:
        """Would splicing ``[a, b)`` beside the kept transforms rewind the cursor? The
        splice sorts stably by start."""
        for os_, oe in occupied:
            if a < oe and os_ < b:
                return True
            if a == b and os_ <= a < oe:           # empty, at or inside one
                return True
            if os_ == oe and a < os_ < b:          # one empty, inside this
                return True
        return False
    for _ti, (idx, tag, node) in enumerate(indexed_targets):
        if cancel_check is not None and _ti % 16 == 0:
            cancel_check("the tree emit")   # ~12 ms/stmt cold
        # a disabled statement degrades to a tracking-only Part
        hoist = idx not in disable
        s, e = node.extent.start.offset, node.extent.end.offset
        if e <= s:
            # a collapsed macro expansion has no own text; splitting could duplicate effects
            skipped += 1
            continue
        errs = [msg for eo, msg in err_offsets if s <= eo <= e]
        if errs:
            # Clang reported an error inside: the AST is error recovery, never transformed,
            # but tracked verbatim (atomic) when its extent is sane so its SASS keeps an anchor.
            # Every statement of one macro use shares its range; the first tracks it.
            xf = _track_unparsed(sp, tag, node, indexed_targets)
        elif any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        elif cache is not None:
            hit = cache.get((idx, hoist))
            if hit is not None:
                xf = _cached_copy(cache, (idx, hoist), hit)
                sp.notes.extend(hit[1])
            else:
                n0 = len(sp.notes)
                sp._ctr = idx * _XF_NS      # private namespace: names unique
                sp.esc_reads = []
                try:
                    with watched_types() as fragile:
                        xf = _build_xform(sp, tag, node, hoist)
                finally:
                    reads, sp.esc_reads = frozenset(sp.esc_reads), None
                if sp._ctr - idx * _XF_NS < _XF_NS:
                    blob = pickle.dumps(xf, pickle.HIGHEST_PROTOCOL)
                    cache[(idx, hoist)] = (pickle.loads(blob), tuple(sp.notes[n0:]), blob,
                                           bool(fragile), reads)
                else:
                    # More than _XF_NS temps in one statement would bleed into the next
                    # target's namespace: rebuild uncached in a private high region.
                    del sp.notes[n0:]
                    sp._ctr = 10**9 + idx * 10**7
                    xf = _build_xform(sp, tag, node, hoist)
        else:
            xf = _build_xform(sp, tag, node, hoist)
        if xf is None or clashes(xf.start, xf.end):
            # a clash after a build is a range that outgrew its node's extent
            skipped += 1
            continue
        if any(xf.start < he and hs < xf.end for hs, he in held):
            # one that wraps a held range (a lambda or brace-less body holding a block) loses its probes: say so
            if not any(hs <= xf.start and xf.end <= he for hs, he in held):
                sp.held_unsplit = getattr(sp, "held_unsplit", []) + [(xf.start, xf.end)]
            skipped += 1
            continue
        xf.target, xf.classes = idx, classify_xform(xf)
        if not xf.atomic and getattr(node, "_lis_wrap", False):
            # A brace-less body's temps need a scope. An atomic degrade emits no temps and
            # no braces, so the fallback ladder stays byte-identical.
            xf.wrap = True
        xforms.append(xf)
        occupied.append((xf.start, xf.end))
        if errs:
            sp.notes.append(
                f"line {node.extent.start.line}: statement left unsplit — "
                f"parse error inside it ({errs[0]}); tracked verbatim "
                "(statement-level lineinfo only)")
        if xf.atomic:
            tracked += 1
        else:
            transformed += 1
    return xforms, transformed, tracked, skipped


def _cached_copy(cache: dict, key, hit):
    """A private copy of a cached xform. A pickle round trip copies the way deepcopy does (an
    object shared inside the xform stays shared) at a fraction of its cost, which every trial
    tree of a salvage search pays once per statement. The bytes are kept beside the entry."""
    if hit[2] is not None:
        return pickle.loads(hit[2])
    blob = pickle.dumps(hit[0], pickle.HIGHEST_PROTOCOL)
    cache[key] = (hit[0], hit[1], blob, *hit[3:])
    return pickle.loads(blob)


def _track_unparsed(sp: Splitter, tag: str, node: "C.Cursor",
                    indexed_targets) -> Optional[_StmtXform]:
    """Tracking-only transform for a statement clang could not fully parse."""
    try:
        xf = sp.make_xform(tag, node, hoist=False)
    except Exception:
        return None
    if xf is None or not (0 <= xf.start < xf.end <= len(sp.src)):
        return None
    for _i, _t, other in indexed_targets:
        if other is not node and xf.start < other.extent.start.offset < xf.end:
            return None
    return xf.unprobed()


def _renumber_temps(xforms: List[_StmtXform], prefix: str) -> None:
    """Renumber temps to ascend in output order (by first appearance)."""
    pat = temp_re(prefix)
    mapping: dict = {}
    for xf in xforms:
        for em in xf.emits:
            for m in pat.finditer(em.code):     # textual order == def-before-use
                if m.group(3) and m.group(3) not in mapping:
                    mapping[m.group(3)] = f"{prefix}{len(mapping)}"
    if not mapping:
        return

    def rename(m):
        return mapping[m.group(3)] if m.group(3) else m.group(0)
    for xf in xforms:
        for em in xf.emits:
            em.code = pat.sub(rename, em.code)
            copy = em.product
            if copy is not None:                    # its operands name the code's temps
                copy.lhs, copy.rhs = pat.sub(rename, copy.lhs), pat.sub(rename, copy.rhs)
            if em.part is not None and em.part.temp:
                em.part.temp = mapping.get(em.part.temp, em.part.temp)


_BUILTIN_HEAD = re.compile(r"^[\s(]*__builtin_\w+\s*\(")


# A statement masquerading as a probe candidate (a macro expanding to `do { ... } while (0)`,
# like the STAMP clock macro in the sm_120a GEMV lab): probes take values only.
_STMT_HEAD = re.compile(r"^\s*(?:do|if|while|for|switch|goto|return|break|continue)\b|^\s*\{")


def _probe_direct_unsafe(text: str) -> bool:
    """Would wrapping ``text`` directly in ``__lis_probe`` make ill-typed NVVM IR or a
    non-expression?"""
    return bool(_BUILTIN_HEAD.match(text)) or bool(_STMT_HEAD.match(text))


def _apply_emit_probes(code: str, probes: List[_Probe], next_id: int,
                       probe_fn: str = "__lis_probe") -> Tuple[str, List[Part], int]:
    """Materialize an emit's instrument-only probes, assigning sub ids from ``next_id`` in
    evaluation order -> ``(rewritten code, parts in id order, the next free id)``."""
    if probes[0].mode == "incr":
        part = probes[0].part
        body, semi = _unsemi(code)
        return f"({body}, {probe_fn}({next_id}, {part.text})){semi}", [part], next_id + 1
    b = code.encode("utf-8")
    n = len(b)
    if any(not (0 <= p.rel_start < p.rel_end <= n) for p in probes):
        return code, [], next_id
    # builtin-headed operands keep their part and id (numbering is positional) but are
    # never wrapped
    skip = {j for j, p in enumerate(probes)
            if _probe_direct_unsafe(
                b[p.rel_start:p.rel_end].decode("utf-8", "replace"))}
    # Nested-interval bracketing: at equal positions closes sort before opens, the wider
    # range opens first, and the later-started range closes first.
    events = []
    for j, p in enumerate(probes):
        events.append((p.rel_start, 1, -p.rel_end, j, True))
        events.append((p.rel_end, 0, -p.rel_start, j, False))
    events.sort(key=lambda ev: ev[:3])
    out = []
    cur = 0
    for pos, _, _, j, is_open in events:
        out.append(b[cur:pos])
        cur = pos
        if j in skip:
            continue
        out.append((f"{probe_fn}({next_id + j}, (".encode() if is_open else b"))"))
    out.append(b[cur:])
    return (b"".join(out).decode("utf-8", "replace"), [p.part for p in probes],
            next_id + len(probes))


_LINE_DIR_RE = re.compile(rb"^[ \t]*#[ \t]*line\b")

#: the first logical line of temps under ``#line`` (line-sensitive sources): above any
#: real line, so a temp's line never collides with source
_HIGH_LINE = 900000


def _splice_file(src: bytes, xforms: List[_StmtXform], comments: bool,
                 instrument: bool, sub_idx0: int, file_label: str,
                 prefix: str = "t",
                 dead_ranges: Optional[List[Tuple[int, int]]] = None,
                 keep_lines: bool = False, probe_fn: str = "__lis_probe",
                 kept_whole: Optional[list] = None, macro_uses=None,
                 disabled: frozenset = frozenset()
                 ) -> Tuple[bytes, List[Part], int, List[int]]:
    """Splice one file's transforms: ``(output bytes, parts, next sub id, line_map)``.
    Source with its own line-sensitive constructs keeps its logical numbering. ``keep_lines``:
    every statement stays on its own lines, so each output line is the source line of the same
    number (a block trace's twins name lines); ``probe_fn`` spells the probe, and ``kept_whole`` collects
    the statements ``keep_lines`` left as written; ``macro_uses`` (the split's macro index, or a callable
    giving it) names the macro invocations a joined statement must not hold; ``disabled`` holds the
    targets the verifier disabled, which stay as written (no glue-line break: see _Splicer.xform).
    ``instrument``: a statement whose split would change what the traced kernel does is emitted as
    written (_StmtXform.instrumented), under its split's target, so a disabled one stays disabled."""
    if instrument:
        xforms = [xf if xf.instrumented is None else dataclasses.replace(xf.instrumented, target=xf.target)
                  for xf in xforms]
    xforms.sort(key=lambda x: x.start)
    _renumber_temps(xforms, prefix)
    sp = _Splicer(src, sub_idx0, dead_ranges, comments and not keep_lines, instrument,
                  keep_lines=keep_lines, probe_fn=probe_fn)
    if kept_whole is not None:
        sp.kept_whole = kept_whole
    sp.macro_uses = macro_uses
    sp.disabled = disabled
    cur = 0
    for xf in xforms:
        if xf.start < cur:
            # _apply_xforms keeps transforms disjoint; an overlap would emit text twice
            raise RuntimeError(
                f"{file_label}: two statement transforms overlap at line "
                f"{sp.orig_line(xf.start)} (bytes {xf.start} < {cur}); the "
                "split would duplicate the text between them")
        sp.verbatim(cur, xf.start)
        if keep_lines:
            sp.xform_in_place(xf)
        else:
            sp.xform(xf)
        cur = xf.end
    sp.verbatim(cur, len(src))
    return sp.finish(file_label)


class _Splicer:
    """One file's output as chunks: each chunk's bytes, whether it lies in a dead range and
    the original line it maps to (``g`` a statement's scaffold line, ``p`` a Part's own
    line or span, ``v`` verbatim source). ``phys`` is the current physical output line;
    ``logical`` the next temp line under ``#line``; ``sub_id`` the next part index (== the
    probe sub_id, a contract with the trace join).

    ``dead`` (instrument_keep) holds interiors of non-traced kernel bodies, blanked in the
    output at the end: newlines and #line directives survive so later numbering is
    untouched, parts inside still register, and every ``out[-1]`` check below behaves as in
    an unpruned build. Parts stay in emission order, which is id order: operand probes fire
    in evaluation order, so no offset-based resort may ever run on that list."""

    def __init__(self, src: bytes, sub_idx0: int, dead_ranges, comments: bool,
                 instrument: bool, keep_lines: bool = False, probe_fn: str = "__lis_probe"):
        self.src = src
        self.comments, self.instrument = comments, instrument
        self.keep_lines, self.probe_fn = keep_lines, probe_fn
        self.kept_whole: list = []
        self.macro_uses = None
        self.disabled: frozenset = frozenset()
        self.line_sensitive = is_line_sensitive(src)
        self.dead = sorted(dead_ranges or [])
        self._newlines = [m.start() for m in re.finditer(b"\n", src)]
        self.out: List[bytes] = []
        self.dead_flags: List[bool] = []
        self.chunk_origin: List[Tuple[int, str]] = []
        self.phys = 1
        self.logical = _HIGH_LINE
        self.sub_id = sub_idx0
        self.parts: List[Part] = []
        self.gen_origin = 1          # the current statement's start line
        # an Inline SASS marked twin (it names the rewriter's __isN_ helpers), and the start of the
        # line where the last statement that named one ends: see _after_glue
        self.marked = b"__is" in src
        self._glue_bol = -1

    def _after_glue(self, xf: _StmtXform) -> bool:
        """Is ``xf`` the rewriter's glue (it names an ``__isN_`` helper, or is the marker loop's exit:
        split_xform.names_inline_sass_glue), or does it start on the line where a glue statement
        ends (the marker loop's own stores, user code after a one-line block)? User code
        before a line's first glue statement, and text that only mentions a helper in a comment,
        keeps its place."""
        if names_inline_sass_glue(self.src, xf.start, xf.end):
            self._glue_bol = self.src.rfind(b"\n", 0, xf.end) + 1
            return True
        return self.src.rfind(b"\n", 0, xf.start) + 1 == self._glue_bol

    def orig_line(self, off: int) -> int:
        """The 1-based source line of byte ``off`` (bisect: the per-statement count was a
        scan of the whole prefix)."""
        return bisect.bisect_left(self._newlines, off) + 1

    def emit(self, s, dead_chunk: bool = False, origin=None) -> None:
        """``origin``: None = the statement's scaffold line ("g"); an int = a Part's own line;
        a (start, end) pair = verbatim multi-line text mapped line for line, clamped to end."""
        self._chunk(s if isinstance(s, bytes) else s.encode("utf-8"), dead_chunk,
                    (self.gen_origin, "g") if origin is None else (origin, "p"))

    def _emit_src(self, a: int, b: int, dead_chunk: bool = False) -> None:
        self._chunk(self.src[a:b], dead_chunk, (self.orig_line(a), "v"))

    def _chunk(self, b: bytes, dead: bool, origin: Tuple[int, str]) -> None:
        self.out.append(b)
        self.dead_flags.append(dead)
        self.chunk_origin.append(origin)
        self.phys += b.count(b"\n")

    def verbatim(self, a: int, b: int) -> None:
        if not self.dead:
            self._emit_src(a, b)
            return
        pos = a
        for da, db in self.dead:
            if db <= pos or da >= b:
                continue
            lo, hi = max(da, pos), min(db, b)
            if lo > pos:
                self._emit_src(pos, lo)
            self._emit_src(lo, hi, dead_chunk=True)
            pos = hi
        if pos < b:
            self._emit_src(pos, b)

    def xform(self, xf: _StmtXform) -> None:
        """One statement's emits: line breaks, the wrap braces and, in line-sensitive
        source, ``#line`` directives around them."""
        out = self.out
        self.gen_origin = self.orig_line(xf.start)
        xdead = any(da <= xf.start < db for da, db in self.dead)
        # An Inline SASS marked twin's glue line holds a block's generated statements, often
        # beside user code. Each of them, and each statement after one on its line, starts a split
        # line of its own, so the restore view can tell a binder's helpers from another binder's and
        # from the user's code by their split line (docs/INLINE_SASS_CONTRACT.md §13). A
        # line-sensitive file keeps its numbering instead. A disabled statement adds no glue break,
        # so disabling it gives back the line breaks it had, but a
        # disabled glue statement still starts the run of statements after it on its line.
        if (self.marked and not self.line_sensitive and self._after_glue(xf)
                and not xf.break_before and xf.target not in self.disabled):
            xf = dataclasses.replace(xf, break_before=True)
        # Atomic xforms re-emit original text and need no #line remap, except loop-header
        # clauses, which insert a physical newline.
        sensitive = self.line_sensitive and (not xf.atomic or xf.break_before or xf.break_after)
        if xf.break_before and not sensitive:
            if out and out[-1].endswith((b" ", b"\t")):
                out[-1] = out[-1].rstrip(b" \t")
            if not (out and out[-1].endswith(b"\n")):
                self.emit(b"\n")
        if xf.wrap:
            # In #line mode the braces ride the statement's own logical lines.
            self.emit(b"{", dead_chunk=xdead)
            if not sensitive:
                self.emit(b"\n", dead_chunk=xdead)
        # Remapping code containing __LINE__ would change its value (`i < __LINE__`): pin
        # such a block to its original line; attribution is merely coarser.
        pinned = sensitive and any("__LINE__" in em.code for em in xf.emits)
        blk_line = self.gen_origin if pinned else self.logical
        if sensitive:
            if out and not out[-1].endswith(b"\n"):
                self.emit(b"\n")
            self.emit(f"#line {blk_line}\n")
        for i, em in enumerate(xf.emits):
            last = i == len(xf.emits) - 1
            self._emit_one(xf, em, i, sensitive, blk_line, xdead)
            if not last or sensitive:
                self.emit("\n")
            if sensitive:
                if pinned:
                    # pinned: every line keeps the original logical line
                    if not last:
                        self.emit(f"#line {blk_line}\n")
                else:
                    blk_line += 1
                self.logical += 1
        end_line = self.orig_line(xf.end)
        if sensitive:
            self.emit(f"#line {end_line}\n")
            if xf.wrap:                   # closed on the statement's own last line
                self.emit(xf.indent + "}", dead_chunk=xdead, origin=end_line)
            if xf.break_after:            # `) {` continues at the header indent
                self.emit(xf.indent, origin=end_line)
        elif xf.wrap:
            self.emit("\n" + xf.indent + "}", dead_chunk=xdead, origin=end_line)
        elif xf.break_after:              # while (\n    <cond>\n) {
            self.emit("\n" + xf.indent, origin=end_line)

    def _macro_in(self, a: int, b: int) -> bool:
        """Does [a, b) invoke a macro? A macro from any header may expand to ``__LINE__`` or an assert, so
        joining the lines of a statement that invokes one could change its value. No index: assume so."""
        mu = self.macro_uses
        if callable(mu):
            try:
                mu = mu()
            except Exception:
                mu = None
            self.macro_uses = mu
        if not isinstance(mu, dict) or not isinstance(mu.get("uses"), dict) or mu.get("failed"):
            return True
        return any(a <= s < b for s in mu["uses"])

    def xform_in_place(self, xf: _StmtXform) -> None:
        """One statement's emits on its own lines (``keep_lines``): joined by spaces, then the
        line breaks its text had, so every later line keeps its number. A statement whose emits
        hold more line breaks than its text, or a multi-line one in a line-sensitive file or that
        invokes a macro, stays as written and registers no part."""
        mark = (len(self.out), len(self.parts), self.sub_id, self.phys)
        self.gen_origin = self.orig_line(xf.start)
        if xf.wrap:
            self.emit(b"{ ")
        for i, em in enumerate(xf.emits):
            self._emit_one(xf, em, i, False, 0, False, lead="" if i == 0 else " ")
        if xf.wrap:
            self.emit(b" }")
        had = self.src.count(b"\n", xf.start, xf.end)
        got = b"".join(self.out[mark[0]:]).count(b"\n")
        # a line-sensitive file (__LINE__, assert or #line anywhere, a macro's included) keeps a multi-line
        # statement whole, since joining it would change a line number it may read
        if got > had or (had > 0 and (self.line_sensitive or self._macro_in(xf.start, xf.end))):
            del self.out[mark[0]:], self.dead_flags[mark[0]:], self.chunk_origin[mark[0]:]
            del self.parts[mark[1]:]
            self.sub_id, self.phys = mark[2], mark[3]
            self._emit_src(xf.start, xf.end)
            self.kept_whole.append((xf.start, xf.end))
        elif had > got:
            # the line breaks the joined emits left out: piece k is the source line k below
            self._chunk(b"\n" * (had - got), False, (self.gen_origin + got, "v"))

    def _emit_one(self, xf: _StmtXform, em, i: int, sensitive: bool, blk_line: int,
                  xdead: bool, lead: Optional[str] = None) -> None:
        """One emit's line: its code (probed when instrumenting, commented), indent, and
        the out and logical lines of the parts it carries. ``lead`` replaces the indent."""
        code = em.code
        # operand/incr probe ids precede the emit's own: they evaluate first
        probe_parts: List[Part] = []
        if self.instrument:
            if em.probes:
                code, probe_parts, self.sub_id = _apply_emit_probes(code, em.probes,
                                                                    self.sub_id, self.probe_fn)
            code = _probe_in_place(code, em, xf, self.sub_id, self.probe_fn)
            if em.not_recorded and not xdead:
                em.part.not_recorded = em.not_recorded
        if self.comments and em.comment is not None:
            # explicit scaffold comment, allowed even on a part-less `} else {`
            code = code + "  // " + em.comment
        elif self.comments and em.part is not None and em.part.temp and em.part.text:
            code = code + "  // " + " ".join(em.part.text.split())[:64]
        # the first emit follows the gap's indent (mid-line); the rest are indented
        first_inline = (i == 0 and not sensitive and not xf.break_before and not xf.wrap)
        if lead is None:
            lead = "" if first_inline else (
                xf.indent + ("    " if xf.wrap else "") + " " * em.indent)
        part = em.part
        for pp in probe_parts + ([part] if part is not None else []):
            pp.out_line = self.phys
            pp.logical_line = (blk_line if sensitive
                               else (pp.start_line if self.line_sensitive else self.phys))
            self.parts.append(pp)
        if part is not None:
            self.sub_id += 1
        origin = None
        if part is not None and part.start_line:
            origin = (part.start_line, max(part.end_line, part.start_line)) if "\n" in code \
                else part.start_line
        self.emit(lead + code, dead_chunk=xdead, origin=origin)

    def finish(self, file_label: str) -> Tuple[bytes, List[Part], int, List[int]]:
        out, src = self.out, self.src
        output_bytes = b"".join(_blank_keeping_line_dirs(c) if f else c
                                for c, f in zip(out, self.dead_flags))
        line_map = _fold_line_map(out, self.chunk_origin, self.phys,
                                  n_orig=src.count(b"\n") + 1)
        # Parts stay in emission order (see the class). Byte offsets become character
        # offsets, which the UI indexes.
        b2c = None if src.isascii() else _byte_to_char_map(src)   # ASCII: they agree
        for p in self.parts:
            p.file = file_label
            if b2c is not None:
                for k in _OFFSETS:
                    setattr(p, k, b2c.get(getattr(p, k), getattr(p, k)))
        return output_bytes, self.parts, self.sub_id, line_map


def _probe_in_place(code: str, em, xf: _StmtXform, sub_id: int,
                    probe_fn: str = "__lis_probe") -> str:
    """An emit's own probe (instrument mode): a value temp's right-hand side, or in place an
    assignment or an atomic statement's own condition. Hoisted conditions and
    forwarded/empty ops are left alone; so is text a probe cannot wrap, and a temp marked
    ``no_probe``. A probe never takes a floating-point product the compiler could still fuse
    into an add (split_xform.Splitter._probe_product), so a product temp (``em.product``) keeps
    the product with the source's uses alone and its probe takes a correctly rounded copy, on the
    same line: ``float t9 = t8 * 0.5f; __lis_probe(13, __lis_rn_mul(t8, 0.5f));`` (t8 holding a
    load ``in[i]``). An operand the copy may not evaluate again is first bound to a local of its
    own, ``__lis_<temp>_0`` or ``_1``: ``float __lis_t4_1 = in[0]++; float t4 = 2.0f *
    __lis_t4_1; __lis_probe(7, __lis_rn_mul(2.0f, __lis_t4_1));``."""
    part = em.part
    if part is not None and part.temp:
        head, sep, tail = code.partition(" = ")
        rhs, semi = _unsemi(tail)
        if not (sep and semi) or _probe_direct_unsafe(rhs) or em.no_probe:
            return code
        if em.product is None:
            return f"{head} = {probe_fn}({sub_id}, {rhs});"
        return _product_probe(head, rhs, em.product, part.temp, sub_id, probe_fn)
    if part is not None and em.probe_ok \
            and (part.assign or (part.cond and part.op == "" and xf.atomic)):
        body, semi = _unsemi(code)
        if not _probe_direct_unsafe(body):
            return f"{probe_fn}({sub_id}, ({body})){semi}"
    return code


def _product_probe(head: str, rhs: str, copy, temp: str, sub_id: int, probe_fn: str) -> str:
    """A product temp's line with its probe of a rounded copy (_probe_in_place)."""
    operands, binds = [copy.lhs, copy.rhs], []
    for k in (0, 1):
        if copy.bind[k]:
            name = f"__lis_{temp}_{k}"
            binds.append(f"{copy.ctype} {name} = {operands[k]}; ")
            operands[k] = name
    a, b = operands
    decl = f"{head} = {a} * {b};" if binds else f"{head} = {rhs};"
    return f"{''.join(binds)}{decl} {probe_fn}({sub_id}, __lis_rn_mul({a}, {b}));"


def _unsemi(code: str) -> Tuple[str, str]:
    """``code`` right-stripped, split from its trailing ``;`` (or "")."""
    body = code.rstrip()
    return (body[:-1], ";") if body.endswith(";") else (body, "")


def _blank_keeping_line_dirs(bts: bytes) -> bytes:
    """A dead chunk: every line emptied but its ``#line`` directives."""
    return b"\n".join(ln if _LINE_DIR_RE.match(ln) else b"" for ln in bts.split(b"\n"))


def _fold_line_map(chunks: List[bytes], origins: List[Tuple[int, str]],
                   n_phys: int, n_orig: int = 0) -> List[int]:
    """``line_map[p - 1]`` = original line of physical output line p. The first chunk that
    puts non-blank text on a line decides its origin, so a generated line with its own Part
    beats a whitespace-only verbatim prefix. Padding counts on from the last origin up to
    ``n_orig``, matching ``logical_line_numbers`` (tests/kernels/pp_constexpr.cu)."""
    line_map: List[int] = []
    blank_only: List[bool] = []
    p = 1
    for chunk, (o0, kind) in zip(chunks, origins):
        pieces = chunk.split(b"\n")
        n = len(pieces)
        span_end = None
        if isinstance(o0, tuple):          # "p" span (see emit())
            o0, span_end = o0
        for i, piece in enumerate(pieces):
            if i > 0:
                p += 1
            if i == n - 1 and i > 0 and piece == b"":
                break                      # ended with "\n": the next line is open
            if kind == "v":
                o = o0 + i
            elif span_end is not None:
                o = min(o0 + i, span_end)
            else:
                o = o0
            nonblank = bool(piece.strip())
            if len(line_map) < p:
                line_map.append(o)
                blank_only.append(not nonblank)
            elif nonblank:
                if blank_only[p - 1] and kind == "p":
                    line_map[p - 1] = o    # the Part's own line wins
                blank_only[p - 1] = False
    last = line_map[-1] if line_map else 1
    while len(line_map) < n_phys:
        if n_orig:
            last = min(last + 1, n_orig)
        line_map.append(last)
    return line_map




# An assert call (not `static_assert(`), comments allowed before the `(`; only a call embeds
# __LINE__ in SASS.
_ASSERT_CALL_RE = re.compile(rb"\bassert(?:\s|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/|//[^\n]*\n)*\(")


def logical_line_numbers(split_src: str) -> List[Optional[int]]:
    """The line the compiler reports for each physical line of a split source: identity
    without line directives, else simulated by the one directive reader (verify.logical_lines:
    #line and GNU linemarkers in every spelling the preprocessor reads). A directive line itself,
    and a line a non-literal argument (`#line KS_ORIGIN`) leaves unknown, is None: better a gap
    than a silently wrong number."""
    from . import verify
    return verify.logical_lines(split_src)


def has_line_directive(src: bytes) -> bool:
    """Whether ``src`` holds a #line directive or a GNU linemarker, read by verify's directive reader."""
    from . import verify
    return verify.has_line_directive(src.decode("utf-8", "replace"))


def is_line_sensitive(src: bytes) -> bool:
    """Whether ``src``'s code reads its own line numbers, so its split keeps them: ``__LINE__``, an
    assert call or a user #line directive (or GNU linemarker)."""
    return b"__LINE__" in src or bool(_ASSERT_CALL_RE.search(src)) or has_line_directive(src)


def _byte_to_char_map(b: bytes) -> dict:
    text = b.decode("utf-8", "replace")
    m, bi = {}, 0
    for ci, ch in enumerate(text):
        m[bi] = ci
        bi += len(ch.encode("utf-8"))
    m[bi] = len(text)
    return m

"""The predict-first split search's decisions, without a compiler.

verify._split_tree_verified publishes a split only after a full proof of exactly that tree. When the
all-split proof shows different machine code, today's search bisected blindly. The 11-02 corpus
(docs/plans/architecture/atlas4-design/split-search-proposal.md) showed that every diverging
statement was one whose split applied one of five rewrites (split_emit.classify_xform), so the
search now compiles one seeded wave: a proof of the tree that keeps every statement of those
classes whole (anchor B, which held on every corpus case), beside fast trials that say where the
exact set lies, and publishes B after that one more serial compile. A background refine then
narrows the whole set to the exact one, and the salvage cache remembers it by statement
signature across edits (remap_aligned).

Everything here is a pure decision over sets and verdicts, so verify.py keeps the compiles and
this module keeps the arithmetic, and tests cover the decisions without nvcc.
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .split_emit import TIER1, TIER2, has_line_directive, logical_line_numbers

#: a trial's verdict: True identical, False different, None unknown (a compile that failed or
#: was cancelled, which the search must never read as a divergence)
Verdict = Optional[bool]


def tiers(classes: Dict[int, Iterable[str]], cand: Iterable[int]) -> Tuple[set, set]:
    """``(T1, T2)``: the candidates whose transform is in tier 1 (SC, TERN, BI) and, of the rest,
    those in tier 2 (PTR, IDX, COND)."""
    t1, t2 = set(), set()
    for g in cand:
        cl = set(classes.get(g) or ())
        if cl & TIER1:
            t1.add(g)
        elif cl & TIER2:
            t2.add(g)
    return t1, t2


@dataclass
class SeedPlan:
    """The seeded wave: what to prove, and what to try beside it. Every set is a set of global
    targets to keep whole on top of ``base`` (the targets already kept whole by focus, a compile
    error, or a file check)."""
    base: set
    t1: set
    t2: set
    anchor_b: set                  # proved: base | t1 | t2 (the tree that held on every corpus case)
    anchor_a: Optional[set]        # tried: base | t1, or None when it is anchor B
    chunks: List[set] = field(default_factory=list)   # tried: base | t1 | (t2 - chunk), one each
    # tried first: the tree that keeps only the compile error's statements whole, when a split
    # compile error named some, so the refine can prove it first
    held_only: Optional[set] = None

    @property
    def trials(self) -> List[set]:
        """The fast trials of the wave: the held-only tree, anchor A, then one per chunk."""
        out = [self.held_only] if self.held_only is not None else []
        out += [self.anchor_a] if self.anchor_a is not None else []
        return out + [self.base | self.t1 | (self.t2 - c) for c in self.chunks]

    @property
    def empty(self) -> bool:
        """No statement is in any class: the wave would prove the all-split tree again."""
        return not (self.t1 or self.t2)


def seed_plan(base: set, t1: set, t2: set, width: int, held: Optional[set] = None) -> SeedPlan:
    """Lay out one wave of ``width`` compiles: anchor B's proof, then, in the slots left, the
    held-only trial (when a compile error ``held`` statements whole), anchor A's trial when it
    differs from B, and chunks of tier 2, each tried with its own chunk split so a failing chunk
    is one that holds a culprit (with independent culprits, exactly one). A width of 1 is one
    compile at a time: the proof alone, no trial beside it."""
    base, t1, t2 = set(base), set(t1), set(t2)
    anchor_b = base | t1 | t2
    slots = max(0, int(width) - 1)
    held_only = None
    if held and slots and (t1 or t2):
        held_only = set(base)
        slots -= 1
    anchor_a = (base | t1) if (t2 and slots) else None
    if anchor_a is not None:
        slots -= 1
    chunks: List[set] = []
    if t2 and slots:
        order = sorted(t2)
        k = max(1, min(len(order), slots))
        chunks = [set(order[j::k]) for j in range(k)]
    return SeedPlan(base=base, t1=t1, t2=t2, anchor_b=anchor_b, anchor_a=anchor_a, chunks=chunks,
                    held_only=held_only)


@dataclass
class SeedOutcome:
    publish: Optional[set]         # the proved set to publish, None when anchor B did not prove
    refine_from: set               # the whole set a background refine should narrow
    first_proof: Optional[set]     # the tree the refine should prove first, if a trial passed it
    failing_chunks: List[set]
    unknown_trials: int


def seed_outcome(plan: SeedPlan, b_identical: bool, verdicts: Sequence[Verdict]) -> SeedOutcome:
    """Read the wave: ``verdicts`` are the fast trials' in ``plan.trials`` order."""
    verdicts = list(verdicts)
    held_ok: Verdict = None
    if plan.held_only is not None:
        held_ok = verdicts[0] if verdicts else None
        verdicts = verdicts[1:]
    a_ok: Verdict = None
    if plan.anchor_a is not None:
        a_ok = verdicts[0] if verdicts else None
        verdicts = verdicts[1:]
    chunk_v = verdicts[:len(plan.chunks)]
    failing = [c for c, ok in zip(plan.chunks, chunk_v) if ok is False]
    unknown = sum(1 for v in ([held_ok] if plan.held_only is not None else [])
                  + ([a_ok] if plan.anchor_a is not None else []) + chunk_v if v is None)
    if not b_identical:
        return SeedOutcome(None, plan.anchor_b, None, failing, unknown)
    first = None
    if held_ok:
        # only the compile error's statements need to stay whole
        first = set(plan.held_only)
    elif a_ok:
        # tier 2 held nothing: the refine proves the tier-1-only tree first (2 to 23 % whole)
        first = set(plan.anchor_a)
    elif failing and all(v is not None for v in chunk_v) and len(chunk_v) == len(plan.chunks):
        # the tier-2 culprits are in the failing chunks: keep those and tier 1, split the rest
        first = set(plan.base) | plan.t1 | set().union(*failing)
    return SeedOutcome(set(plan.anchor_b), plan.t1 | plan.t2, first, failing, unknown)


def remap_aligned(old_sigs: Sequence[str], new_sigs: Sequence[str],
                  old_keep: Iterable[int]) -> Tuple[set, List[int]]:
    """Carry old statement positions to new ones across an edit, aligned the way a diff aligns
    lines: ``(the kept positions, now in new numbering; the new positions with no old
    counterpart)``. Unlike pairing by occurrence rank, an insertion before the first of two
    equal statements does not shift the second's memory onto the first. Advisory: every tree
    built from the result is still proved."""
    keep = set(old_keep)
    mapped: set = set()
    paired: set = set()
    sm = difflib.SequenceMatcher(a=list(old_sigs), b=list(new_sigs), autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            paired.add(j1 + k)
            if i1 + k in keep:
                mapped.add(j1 + k)
    unknown = [j for j in range(len(new_sigs)) if j not in paired]
    return mapped, unknown


_ERROR_LINE = re.compile(r"^(?P<file>[^\n(]+)\((?P<line>\d+)\)(?::\d+)?: (?:error|fatal error)",
                         re.MULTILINE)


def error_lines(stderr: str) -> Dict[str, List[int]]:
    """The ``<file>(<line>): error`` lines of a compiler's stderr, by file as spelled."""
    out: Dict[str, List[int]] = {}
    for m in _ERROR_LINE.finditer(stderr or ""):
        out.setdefault(m.group("file").strip(), []).append(int(m.group("line")))
    return out


def targets_at_errors(stderr: str, files: Sequence, targets_by_rel: Dict[str, List[Tuple[int, int, int]]]
                      ) -> set:
    """The global targets whose statement holds an original line a split compile error names.

    ``files`` are the emit's TreeFile records (``path`` and ``line_map``, split line -> original
    line, 1-based); ``targets_by_rel`` maps each project-relative path to ``(global target,
    first line, last line)`` triples. A split line that maps to no original line, or an error in
    a file the splitter did not write, names no target. Of the targets holding a line, the
    innermost (the shortest) is the one the compiler complained about."""
    by_rel = {f.path: f for f in files}
    held: set = set()
    for spelled, lines in error_lines(stderr).items():
        norm = spelled.replace(os.sep, "/")
        # the longest project path the spelling ends with: sub/h.cuh is not h.cuh
        rel = max((p for p in by_rel if norm == p or norm.endswith("/" + p)), key=len, default=None)
        if rel is None:
            continue
        lmap = getattr(by_rel[rel], "line_map", None)
        split_src = getattr(by_rel[rel], "output_src", None) or ""
        # the compiler reports logical lines, which a line-sensitive file's #line directives (or
        # the user's own, in any spelling) move: find the physical split lines that carry each one
        logical = logical_line_numbers(split_src) if has_line_directive(split_src.encode()) else None
        for ln in lines:
            physical = [ln] if logical is None else [i + 1 for i, lg in enumerate(logical) if lg == ln]
            orig = None
            for pl in physical:
                if isinstance(lmap, list):
                    orig = lmap[pl - 1] if 0 < pl <= len(lmap) else None
                elif isinstance(lmap, dict):
                    orig = lmap.get(pl, lmap.get(str(pl)))
                else:
                    orig = pl        # a verbatim file keeps its own numbering
                if orig:
                    break
            if not orig:
                continue
            holders = [(e - s, g) for g, s, e in targets_by_rel.get(rel, []) if s <= orig <= e]
            if holders:
                held.add(min(holders)[1])
    return held


#: what one whole-TU compiler run may take; the width leaves this much of the container's
#: headroom per trial (a 433-line kernel's nvcc peaks near 1.2 GB on the host)
PER_COMPILE_BYTES = 1536 * 1024 * 1024


def width_for(n_jobs: int, cores: int, load1: Optional[float], headroom: Optional[int],
              env: Optional[str] = None, per_compile: int = PER_COMPILE_BYTES,
              cap: int = 24) -> int:
    """How many trial compiles to run at once: the cores not already busy (the one-minute load
    taken off the count; ``load1`` is None under a CPU quota, whose cores are this container's
    own whatever the box's load), at least 4 (a floor tuned on a 24-thread box), bounded by the
    container's memory headroom at one compile each, never more than ``cap`` or than
    ``n_jobs``, and at least 1. ``env`` (KSCOPE_FAST_TRIAL_JOBS) overrides the whole rule,
    within 1 to 64."""
    if env:
        try:
            return max(1, min(64, int(env), n_jobs or 1))
        except ValueError:
            pass
    free = int(cores) - int(round(load1)) if load1 is not None else int(cores)
    w = max(4, free)
    if headroom is not None:
        w = min(w, max(1, int(headroom // max(1, per_compile))))
    return max(1, min(cap, w, n_jobs or 1))


def memory_record(unsplit: Dict[str, List[int]], sigs: Dict[str, List[str]], file_sha: Dict[str, str],
                  exact: bool, kind: str, compiler: Optional[str] = None, **more) -> dict:
    """The salvage-cache entry the search writes: the statements kept whole per file as positions
    in that file's statement list, each file's statement signatures and bytes, whether the set
    is exact or still refining, and the outcome's kind ("split", "verbatim" or "identical")."""
    return {"memory": 2, "kind": kind, "exact": bool(exact),
            "unsplit": {f: sorted(set(v)) for f, v in unsplit.items() if v},
            "stmt_sigs": dict(sigs), "files": dict(file_sha), "compiler": compiler, **more}


def remembered_unsplit(entry: Optional[dict], sigs_now: Dict[str, List[str]],
                       by_file: Dict[str, List[int]]) -> Optional[Tuple[set, set]]:
    """The remembered whole set carried onto this build's statements: ``(R, new)`` as global
    targets, where ``new`` are the statements the memory does not know (new or changed), or
    None when the entry is not a memory record or remembers no split outcome."""
    if not entry or entry.get("memory") != 2 or entry.get("kind") not in ("split", "verbatim"):
        return None
    old_sigs = entry.get("stmt_sigs") or {}
    old_unsplit = entry.get("unsplit") or {}
    r_set: set = set()
    new: set = set()
    for rel, gis in by_file.items():
        now = sigs_now.get(rel)
        if now is None or len(now) != len(gis):
            continue
        old = old_sigs.get(rel)
        if old is None:
            new.update(gis)                 # a file the memory never saw
            continue
        keep = {i for i in (old_unsplit.get(rel) or []) if isinstance(i, int)}
        if list(old) == list(now):
            mapped, unknown = keep, []
        else:
            mapped, unknown = remap_aligned(old, now, keep)
        r_set.update(gis[i] for i in mapped if i < len(gis))
        new.update(gis[i] for i in unknown if i < len(gis))
    return r_set, new

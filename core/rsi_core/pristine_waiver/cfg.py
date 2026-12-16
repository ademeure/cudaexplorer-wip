"""Control-flow graph, Tarjan SCC reachability, call-context stepping, and unified reaching-def walker.

Pure, standard library only.
"""
from __future__ import annotations

import bisect
import re
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..sass_text import PCREL_RE, may_fall_through
from .model import (
    Program,
    Unread,
    _control_rows,
    _kills_at,
    _landings,
    _once,
    _roots,
    _rows_rw,
    _target_row,
    _writes_at,
)
from .tokens import (
    _BAKE,
    _BANK_WRITERS,
    _BAR_RE,
    _CONTROL_ROOTS,
    _ENDS_LANES,
    _FALL_ENDS,
    _GUARD_PREFIX,
    _RECONVERGES,
    _RET_HEAD,
    _TOP,
    CALL_DEPTH,
    _always_runs,
    _opcode_tok,
    opcode_root,
)


def _reach_bits(succ, sources: List[int]) -> Tuple[Dict[int, int], int]:
    """``({row: mask}, unknown)``: bit i of a row's mask is set when ``sources[i]`` reaches it (itself
    included), and of ``unknown`` when it reaches a row whose successors are unknown (None). One pass
    over the rows the sources reach: their strongly connected components (Tarjan), then each
    component's bits pushed to its successors in topological order (a walk from each source was
    O(sources x rows))."""
    index: Dict[int, int] = {}
    low: Dict[int, int] = {}
    comp: Dict[int, int] = {}
    comps: List[List[int]] = []         # a component comes after every component it reaches
    stack: List[int] = []
    edges: Dict[int, Optional[Sequence[int]]] = {}
    for s in sources:
        work = [] if s in index else [(s, None)]
        while work:
            v, it = work[-1]
            if it is None:                  # first visit
                index[v] = low[v] = len(index)
                stack.append(v)
                ss = succ[v]
                edges[v] = ss
                it = iter(ss or ())
                work[-1] = (v, it)
            for x in it:
                if x not in index:
                    work.append((x, None))
                    break
                if x not in comp:           # still on the stack
                    low[v] = min(low[v], index[x])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comps.append([])
                    while v not in comp:
                        comp[stack[-1]] = len(comps) - 1
                        comps[-1].append(stack.pop())
    mask = [0] * len(comps)
    for i, s in enumerate(sources):
        mask[comp[s]] |= 1 << i
    unknown = 0
    for c in range(len(comps) - 1, -1, -1):
        mc = mask[c]
        for v in comps[c]:
            ss = edges[v]
            if ss is None:
                unknown |= mc
            else:
                for x in ss:
                    mask[comp[x]] |= mc
    return {v: mask[c] for v, c in comp.items()}, unknown


def _collective_ends(prog: Program, succ) -> Dict[int, List[int]]:
    """ENDCOLLECTIVE successors as sass_sched.cfg sees them: fall-through plus each enclosing
    collective's W/L; unknown when no region holds it or a label is unreadable."""
    roots = _roots(prog)
    n = len(roots)
    label = {k: _target_row(prog, k) for k, root in enumerate(roots)
             if root == "WARPSYNC" and ".COLLECTIVE" in (prog.texts[k] or "")}
    ends = [k for k, root in enumerate(roots) if root == "ENDCOLLECTIVE"]
    if not ends:
        return {}
    bits, unknown = _reach_bits(succ, list(label))
    out = {}
    for e in ends:
        # the regions whose W reaches e, or reaches a row that goes anywhere
        seen = unknown | bits.get(e, 0)
        by = [w for i, w in enumerate(label) if seen >> i & 1]
        if any(label[w] is None for w in by):
            continue
        held = sorted(w for w in by if w < e < label[w])
        if not held or e + 1 >= n:
            continue            # (off the rows' end: code nobody shows us)
        out[e] = sorted(set([e + 1] + [x for w in held for x in (w, label[w])]))
    return out


def _successors(prog: Program) -> List[Optional[List[int]]]:
    roots = _roots(prog)
    n = len(roots)
    bssy: Dict[str, List[int]] = {}
    for k, root in enumerate(roots):
        if root == "BSSY":
            t = prog.texts[k]
            m = _BAR_RE.search((t or "").split(None, 1)[-1])
            r = _target_row(prog, k)
            key = m.group(0) if m else "?"
            bssy.setdefault(key, []).append(-1 if r is None else r)
    out: List[Optional[List[int]]] = []
    for k, root in enumerate(roots):
        t = prog.texts[k]
        nxt = [k + 1] if k + 1 < n else []
        falls = root not in _FALL_ENDS or may_fall_through(t)
        if falls and not nxt:
            out.append(_TOP)    # off the rows' end: code nobody shows us
            continue
        succ = list(nxt) if falls else []
        if root in ("BRA", "CALL"):
            r = _target_row(prog, k)
            if r is None:
                out.append(_TOP)
                continue
            succ.append(r)
            if root == "CALL":
                succ += nxt
        elif root in ("BRX", "BRXU", "JMX", "JMXU", "JMP", "RET"):
            if not prog._resolved_ok(k):
                out.append(_TOP)
                continue
            succ += [int(x) for x in prog.resolved[k]]
        elif root == "BSYNC" and prog._resolved_ok(k):
            # the caller's pairing (the scheduler of record's, sass_sched.cfg.bsync_resume)
            succ += [int(x) for x in prog.resolved[k]]
        elif root == "BSYNC":
            m = _BAR_RE.search((t or "").split(None, 1)[-1])
            tg = bssy.get(m.group(0) if m else "?")
            if not tg or -1 in tg:
                out.append(_TOP)
                continue
            succ += tg
        elif root == "WARPSYNC" and ".COLLECTIVE" in (t or ""):
            # Collective label is a branch while the warp has not converged.
            r = _target_row(prog, k)
            if r is None:
                out.append(_TOP)
                continue
            succ += [r] + nxt
        elif root == "BPT" and _opcode_tok(t) == "BPT.TRAP":
            # PTX trap and brkpt: it ends the kernel or a debugger resumes it at the next row
            # (sass_sched/CFG.md "Traps"), so the fall-through covers both unless proven
            if k in prog.noreturn_traps:
                succ = []
        elif root in ("CALLU", "CALLA", "RETU", "LONGJMP", "JCAL", "BPT", "RTT",
                      "ENDCOLLECTIVE", "BRK", "CONT", "SSY", "PBK", "PCNT"):
            out.append(_TOP)    # (an ENDCOLLECTIVE: _collective_ends below)
            continue
        out.append(sorted(set(x for x in succ if 0 <= x < n)))
    for e, ss in _collective_ends(prog, out).items():
        out[e] = ss
    return out


def _succ_of(prog: Program) -> List[Optional[List[int]]]:
    succ = getattr(prog, "_succ_cache", None)
    if succ is None:
        succ = _successors(prog)
        object.__setattr__(prog, "_succ_cache", succ)
    return succ


def _preds(prog: Program) -> List[List[int]]:
    def build():
        pred: List[List[int]] = [[] for _ in prog.texts]
        for k, ss in enumerate(_succ_of(prog)):
            for x in ss or ():
                pred[x].append(k)
        return pred
    return _once(prog, "_preds", build)


def _reaches(prog: Program, k: int, rows: set) -> bool:
    """Unknown successors say True; only False proves no value reaches those reads."""
    succ = _succ_of(prog)
    seen, todo = set(), [k]
    while todo:
        ss = succ[todo.pop()]
        if ss is None:
            return True
        for y in ss:
            if y in rows:
                return True
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return False


def _reaches_top(prog: Program) -> bool:
    """Does the launch reach a row that may go anywhere? Then any row may run after any other;
    else a row runs only on the edges the successors name (a function's trailing padding,
    which nothing reaches, falls off its end harmlessly)."""
    succ = _succ_of(prog)
    seen, todo = {0}, [0] if succ else []
    while todo:
        ss = succ[todo.pop()]
        if ss is None:
            return True
        for y in ss:
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return False


def _reentered(prog: Program, j: int, i: int) -> bool:
    """Can a path leaving j..i come back at a landing in j+1..i? Unknowns say True."""
    lands = _once(prog, "_land_sorted", lambda: sorted(_landings(prog)))
    inner = set(lands[bisect.bisect_right(lands, j):bisect.bisect_right(lands, i)])
    if not inner:
        return False
    succ = _succ_of(prog)
    for k in range(j, i + 1):
        if succ[k] is None:
            return True
        for y in succ[k]:
            if j < y <= i:
                continue
            if y in inner or _reaches(prog, y, inner):
                return True
    return False


def call_context_step(x: int, succ: Sequence[int], stack: tuple, *, callee: Optional[int] = None,
                      returns: Optional[Sequence[int]] = None) -> List[Tuple[int, tuple]]:
    """The successor states of row ``x`` (its successor rows ``succ``) on a walk whose state is (row,
    the CALLs it entered, innermost last), so a callee returns only where it was called from: the walks
    of this waiver (``_ctx_next``), KernelBox's landings (``run_dead``) and its shipped-walk windows
    (``sched_check._call_path_rows``) share it.

    ``callee``: when ``x`` is a CALL whose callee the walk may enter, that callee's first row, entered
    with ``x`` pushed; the CALL's edge to its next row stays. ``returns``: when ``x`` is a RET, the rows
    it may return to, each the row after a CALL whose return address is proven to reach it (the
    scheduler's ``proven_transfers``, a graph's return sites). Under an entered CALL whose next row is
    one of them, the RET goes there alone (and to its own next row when it is guarded); otherwise (no
    CALL entered: a walk that began inside the callee, or came in by a branch; past ``CALL_DEPTH``
    CALLs; or a top CALL the RET is not proven to return to) it goes to every one, as the graph has it,
    with an empty stack, since what it was entered by is no longer known. Anything the graph leaves
    unresolved stays the caller's to refuse: this only narrows the returns of a RET the graph
    resolved."""
    if callee is not None:
        inner = stack + (x,) if len(stack) < CALL_DEPTH else ()
        return [(y, inner if y == callee else stack) for y in succ]
    if returns is None:
        return [(y, stack) for y in succ]
    back = set(returns)
    if stack and stack[-1] + 1 in back:
        return [(stack[-1] + 1, stack[:-1])] + [(y, stack) for y in succ if y not in back]
    return [(y, () if y in back else stack) for y in succ]


def _calls_of(prog: Program) -> Dict[int, int]:
    """{CALL row: its callee's first row} for each CALL whose target the graph names."""
    def build():
        succ = _succ_of(prog)
        roots = _roots(prog)
        out = {}
        for k, root in enumerate(roots):
            if root == "CALL" and succ[k] is not None:
                r = _target_row(prog, k)
                if r is not None:
                    out[k] = r
        return out
    return _once(prog, "_calls", build)


def _ctx_steps(prog: Program) -> List[tuple]:
    """Each row's (successors, the callee a CALL enters, the rows a resolved RET returns to), what
    _ctx_next reads, found once per program rather than at each of a walk's steps."""
    def build():
        succ, calls, roots = _succ_of(prog), _calls_of(prog), _roots(prog)
        out = []
        for x, root in enumerate(roots):
            returns = None
            if root == "RET" and prog._resolved_ok(x):
                returns = tuple(int(r) for r in prog.resolved[x])
            out.append((succ[x], calls.get(x), returns))
        return out
    return _once(prog, "_ctx_steps", build)


def _ctx_next(prog: Program, x: int, stack: tuple) -> Optional[List[Tuple[int, tuple]]]:
    """``call_context_step`` on this program's graph, or None where it cannot name the successors."""
    succ, callee, returns = _ctx_steps(prog)[x]
    if succ is None:
        return None
    return call_context_step(x, succ, stack, callee=callee, returns=returns)


def _backward_defs(
    prog: Program,
    start_preds: Sequence[int],
    *,
    write_kill,
    pred_filter=None,
    step_filter=None,
    entry_bail=None,
    require_nonempty: bool = False,
) -> Optional[FrozenSet[int]]:
    """Shared backward reaching-definition DFS over ``_preds(prog)``.

    ``write_kill(v)`` returns ``(is_write, is_kill)``, or ``None`` to abort and return ``None``.
    ``pred_filter(v)`` failing returns ``None`` (path escaped region).
    ``step_filter`` filters which predecessors are pushed onto the worklist.
    ``entry_bail(v)`` returning True on a non-killed node returns ``None``.
    """
    todo = list(start_preds)
    if require_nonempty and not todo:
        return None
    preds = _preds(prog)
    seen: set = set()
    out: set = set()
    while todo:
        v = todo.pop()
        if pred_filter is not None and not pred_filter(v):
            return None
        if v in seen:
            continue
        seen.add(v)
        wk = write_kill(v)
        if wk is None:
            return None
        writes, kills = wk
        if writes:
            out.add(v)
            if kills:
                continue
        if entry_bail is not None and entry_bail(v):
            return None
        nxts = preds[v]
        if step_filter is not None:
            todo.extend(q for q in nxts if step_filter(q))
        else:
            todo.extend(nxts)
    return frozenset(out)


def _writes_reaching(prog: Program, k: int, reg: str) -> Optional[FrozenSet[int]]:
    """The rows whose write of ``reg`` may be the last before row ``k``, or None when launch may
    reach ``k`` with ``reg`` unwritten. A guarded write may not run, so the walk goes on past it."""
    if k == 0:
        return None
    preds = _preds(prog)

    def check(v: int) -> Tuple[bool, bool]:
        w = reg in _writes_at(prog, v)
        return w, (w and reg in _kills_at(prog, v))

    return _backward_defs(
        prog, preds[k], write_kill=check,
        entry_bail=lambda v: v == 0 or not preds[v],
        require_nonempty=True)


def _defs_reaching(prog: Program, region: range, r: int, x: str) -> Optional[FrozenSet[int]]:
    """The rows of ``region`` whose write of ``x`` may reach row ``r`` of it, or None when lanes
    may reach ``r`` from the region's entry with no sure write of ``x`` on the way."""
    if r == region.start:
        return None

    def check(v: int) -> Tuple[bool, bool]:
        w = x in _writes_at(prog, v)
        return w, (w and x in _kills_at(prog, v))

    return _backward_defs(
        prog, _preds(prog)[r], write_kill=check,
        pred_filter=region.__contains__,
        entry_bail=lambda v: v == region.start)


def _pred_writers(prog: Program, k: int, reg: str) -> FrozenSet[int]:
    """The rows whose write of predicate ``reg`` may be the last before row ``k``. A row that does not
    name ``reg`` (and is no write of the whole bank) writes no predicate, so the walk reads no other
    row's registers, and a row whose registers cannot be read counts as a writer that kills nothing."""
    name = re.compile(r"(?<![A-Za-z0-9_.])%s(?![0-9])" % re.escape(reg))
    roots = _roots(prog)

    def check(v: int) -> Tuple[bool, bool]:
        text = prog.texts[v] or ""
        if roots[v] in _BANK_WRITERS or name.search(_GUARD_PREFIX.sub("", text)):
            try:
                w = reg in _writes_at(prog, v)
                return w, (w and reg in _kills_at(prog, v))
            except Unread:
                return True, False
        return False, False

    got = _backward_defs(prog, _preds(prog)[k], write_kill=check)
    return frozenset() if got is None else got


def _past_inserted(prog: Program, r: Optional[int]) -> Optional[int]:
    """The first original row at or past ``r`` across rows the edit inserted, none a control row:
    a branch that lands on a row inserted at its label still reaches the row it reached."""
    roots = _roots(prog)
    n = len(prog.pcs)
    while r is not None and r < n and prog.pcs[r] is None and roots[r] not in _CONTROL_ROOTS:
        r += 1
    return r if r is None or r < n else None


def _same_row(edited: Program, k: int, pristine: Program, p: int,
              past_inserted: bool = False) -> bool:
    """A kept row's text is unchanged, a moved branch literal allowed only with the same head and
    original target (with ``past_inserted``, one reached across rows inserted at its label), a
    moved RET.REL base or return address only where it names the same row."""
    a, b = (edited.texts[k] or "").strip(), (pristine.texts[p] or "").strip()
    ma = PCREL_RE.match(a.split(";", 1)[0].strip())
    mb = PCREL_RE.match(b.split(";", 1)[0].strip())
    if ma is None and mb is None:
        ra, rb = _RET_HEAD.match(a), _RET_HEAD.match(b)
        if a != b and ra and rb and ra.group(1) == rb.group(1):
            # a base our decoder spells from the row's own address moves with the row: the same
            # return when the proof lands both on the same rows of the original
            if not (edited._resolved_ok(k) and pristine._resolved_ok(p)):
                return False
            le = {edited.pcs[int(t)] for t in edited.resolved[k]}
            return None not in le and le == {pristine.pcs[int(t)] for t in pristine.resolved[p]}
        ba, bb = _BAKE.match(a), _BAKE.match(b)
        if a != b and ba and bb and ba.group(1) == bb.group(1) \
                and k in edited.return_defs and p in pristine.return_defs:
            # the return address of the same CALL, which the proof says only that CALL's
            # callee reads, to return there
            ce, cp = edited.return_defs[k], pristine.return_defs[p]
            return edited.pcs[ce] is not None and edited.pcs[ce] == pristine.pcs[cp]
        return a == b
    if ma is None or mb is None or ma.group("head") != mb.group("head"):
        return False
    # a PC-relative row, equal text or not: its target, by original pc
    te, tp = _target_row(edited, k), _target_row(pristine, p)
    if past_inserted:
        te = _past_inserted(edited, te)
    if te is None and tp is None:
        return a == b           # neither names a row: the text decides
    return te is not None and tp is not None and edited.pcs[te] is not None \
        and edited.pcs[te] == pristine.pcs[tp]


def _control_gone(prog: Program, pristine: Program) -> bool:
    """Was an original control row removed or rewritten, even at its own PC?"""
    for k in _control_rows(pristine):
        e = prog.row_of(pristine.pcs[k])
        if e is None or not _same_row(prog, e, pristine, k, past_inserted=True):
            return True
    return False


def _kept_in_order(prog: Program) -> bool:
    kept = [pc for pc in prog.pcs if pc is not None]
    return kept == sorted(kept)


def _inserted(prog: Program) -> tuple:
    """(inserted rows, their predicate-bank moves, their control rows)."""
    roots = _roots(prog)
    ins = [k for k, pc in enumerate(prog.pcs) if pc is None]
    return (ins, [k for k in ins if roots[k] in _BANK_WRITERS],
            [k for k in ins if roots[k] in _CONTROL_ROOTS])


def _next_kept(prog: Program, start: List[int], kept,
               passed: Optional[list] = None) -> Optional[set]:
    succ = _succ_of(prog)
    out, seen, todo = set(), set(), list(start)
    while todo:
        y = todo.pop()
        if y in seen:
            continue
        seen.add(y)
        if kept(y):
            out.add(y)
            continue
        if passed is not None:
            passed.append(y)
        if succ[y] is None:
            return None
        todo.extend(succ[y])
    return out


def _compute_kept_edges_preserved(prog: Program, pristine: Program) -> bool:
    in_e = lambda y: prog.pcs[y] is not None                         # noqa: E731
    in_p = lambda y: prog.row_of(pristine.pcs[y]) is not None         # noqa: E731
    succ_e, succ_p = _succ_of(prog), _succ_of(pristine)
    roots_e, roots_p = _roots(prog), _roots(pristine)
    pairs = [([0], [0])] if prog.texts and pristine.texts else []
    for k, pc in enumerate(prog.pcs):
        if pc is None:
            continue
        p = pristine.row_of(pc)
        if p is None:
            return False
        sp = succ_p[p]
        if (roots_e[k] in _CONTROL_ROOTS or roots_p[p] in _CONTROL_ROOTS) \
                and not _same_row(prog, k, pristine, p, past_inserted=True):
            return False        # a control row rewritten in place (a NOP)
        if succ_e[k] is None and sp is None and _same_row(prog, k, pristine, p, past_inserted=True):
            continue            # the original's own transfer to anywhere, kept
        if succ_e[k] is None or sp is None:
            return False
        pairs.append((succ_e[k], sp))
    for se, sp in pairs:
        e = _next_kept(prog, se, in_e)
        gone: list = []
        o = _next_kept(pristine, sp, in_p, gone)
        if e is None or o is None or \
                {prog.pcs[y] for y in e} - {pristine.pcs[y] for y in o}:
            return False
        # Deleted control must preserve continuing lanes and reconvergence.
        # A closed deleted region (e.g. marker loop) passes; deleted exits do not.
        # If edited paths reach no kept row, they only remove lanes; otherwise
        # the sets of next kept rows must match exactly.
        ctl = [y for y in gone if roots_p[y] in _CONTROL_ROOTS]
        if ctl and (any(roots_p[y] in _ENDS_LANES | _RECONVERGES for y in ctl)
                    or (e and {prog.pcs[y] for y in e}
                        != {pristine.pcs[y] for y in o})):
            return False
    return True


def _kept_edges_preserved(prog: Program, pristine: Program) -> bool:
    """Every edited path between kept rows must be an original path through possibly deleted rows.
    Cached per pristine: a ``pair_window`` call that takes a program as its own pristine must not
    answer a later judge of it against the real one."""
    got = getattr(prog, "_edges_ok", None)
    if got is not None and got[0] is pristine:
        return got[1]
    res = _compute_kept_edges_preserved(prog, pristine)
    object.__setattr__(prog, "_edges_ok", (pristine, res))
    return res


def _transfers_kept(prog: Program, pristine: Program, land_e, land_p) -> Optional[str]:
    """None when the edit's transfers keep the original's paths, else the refusal."""
    # Inserted transfers may skip definitions even at existing landings;
    # kept transfers must retain their original targets.
    for k in _control_rows(prog):
        pc = prog.pcs[k]
        r = _target_row(prog, k)
        ext = [int(x) for x in ((prog.resolved or {}).get(k) or ())] \
            if prog._resolved_ok(k) else []
        dests = ([r] if r is not None else []) + ext
        if pc is None:
            if any(prog.pcs[d] is not None for d in dests):
                return ("an inserted transfer lands on the original's rows; a "
                        "guard of the pair may be reached another way")
        else:
            p = pristine.row_of(pc)
            if p is not None and not _same_row(prog, k, pristine, p):
                return ("a branch of the original lands elsewhere; a guard of "
                        "the pair may be reached another way")
    entered = {prog.pcs[k] for k in land_e if prog.pcs[k] is not None}
    known = {pristine.pcs[k] for k in land_p}
    if entered - known:
        return ("the edit branches into the original's rows where the original "
                "never lands; a guard of the pair may be reached another way")
    return None


def _rewritten_writes(prog: Program, pristine: Program,
                      replaced: FrozenSet[int] = frozenset(), edited_rw=None, pristine_rw=None) -> frozenset:
    """What the original's rows the edit deleted or rewrote write, and what its rewritten
    kept rows write: a guard that depends on any of it is perturbed. ``replaced``: deleted rows of
    the original an opaque run stands in for (``_opaque_excused``), left out."""
    out: set = set()
    before = enumerate(_rows_rw(pristine)) if pristine_rw is None else pristine_rw.items()
    after = enumerate(_rows_rw(prog)) if edited_rw is None else edited_rw.items()
    for k, (_, writes) in before:
        if writes and k not in replaced:
            e = prog.row_of(pristine.pcs[k])
            if e is None or not _same_row(prog, e, pristine, k):
                out |= writes
    for k, (_, writes) in after:
        pc = prog.pcs[k]
        p = pristine.row_of(pc) if pc is not None else None
        if p is not None and not _same_row(prog, k, pristine, p):
            out |= writes
    return frozenset(out)


def _listing_row(pristine: Program, p: int) -> str:
    """Row ``p`` of the original as the pre-patch listing counts it (from 1), with its text."""
    return f"row {p + 1} of the pre-patch listing (`{(pristine.texts[p] or '').strip().rstrip(';')}`)"


def inherited_traps(texts: Sequence[str], pcs: Sequence[Optional[int]],
                    pristine: Program) -> frozenset:
    """The rows of an edited program (``texts``, original ``pcs``) that are unguarded traps the
    original proves never return (``pristine.noreturn_traps``): whether a trap returns is the
    original's PTX (``trap`` or ``brkpt``), which the row keeps, while the proof reads ptxas's
    layout, which rows inserted after a trap would hide (sass_sched/CFG.md "Traps")."""
    return frozenset(
        k for k, (t, pc) in enumerate(zip(texts, pcs))
        if pc is not None and pristine.row_of(pc) in pristine.noreturn_traps
        and _opcode_tok(t) == "BPT.TRAP" and _always_runs(t))

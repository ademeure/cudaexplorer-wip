"""The guard law: the spacing a predicate write needs before a guarded or data
read of it, and the walk that finds the short paths."""

import re

from analyze_deps import BRANCH_TGT_RE
from stall_laws import guard_latency, guard_law_floor, GUARD_TXT_RE, PRED_RE, UGUARD_TXT_RE
from stall_rows import _contract_arch, guard_may_skip, _never_runs




GUARD_LAW_PRODUCERS = frozenset((
    "ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "LOP3", "ELECT", "VOTE",
    "R2UR"))
#: the guard walk's control rows: USETMAXREG ends it, the others take
#: _guard_successors' edges
_GUARD_WALK_ENDS = frozenset((
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "RET", "CALL", "BSYNC",
    "BSSY", "WARPSYNC", "BAR", "BREAK", "KILL",
    # ptxas guards across a register-pool sync at 10 leaning on its wait
    "USETMAXREG"))
#: BSSY and BREAK neither move control nor wait; BSYNC, WARPSYNC and BAR wait,
#: so the stall sum stays a lower bound
_GUARD_WALK_THROUGH = frozenset(("BSSY", "BREAK", "BSYNC", "WARPSYNC", "BAR"))
_GUARD_WALK_BRANCHES = frozenset(("BRA", "JMP"))
#: transfers whose taken edge goes where the rows do not say: only the next row
_GUARD_WALK_FALLS = frozenset(("EXIT", "KILL", "RET", "BRX", "BRXU", "JMX",
                               "JMXU"))
GUARD_DATA_READERS = frozenset(('ISETP', 'SEL', 'FSEL', 'PLOP3', 'LEA', 'FSETP', 'P2R', 'IADD3', 'DSETP', 'R2P', 'IADD', 'IMAD', 'LOP3', 'HSETP2'))
_UPRED_RE = re.compile(r"UP[0-6]")
_BRAU_UP_RE = re.compile(
    r"^(?:@!?U?P[T0-6]\s+)?BRA\.U(?:\.\w+)*\s+(?:!?P[T0-6],\s*)?!?(UP[0-6])\b")
#: uniform-predicate producers -> (guard need, BRA.U need, data-read need)
_UP_LAW = {"UISETP": (11, 9, 4), "ULOP3": (11, 9, 4), "UPLOP3": (11, 9, 4),
           "UFSETP": (11, 9, 4), "VOTEU": (5, 2, 1)}
_UP_LAW_OTHER = (11, 9, 4)
_UP_LAW_ARCH = {}


def _up_law_of(over, root):
    law = _UP_LAW.get(root, _UP_LAW_OTHER)
    up = over.get(root)
    return law if up is None else tuple(max(a, b) for a, b in zip(law, up))


def up_law(arch, root):
    """(guard need, BRA.U need, data-read need) of a fixed-latency UPn writer."""
    return _up_law_of(_UP_LAW_ARCH.get(_contract_arch(arch)) or {}, root)


#: sm_75's guard law is 12 (81,610 reads), so the check is off below sm_90
_GUARD_MIN_SM = 90
#: ... except sm_80 and sm_89, censused at depth: their words meet sm_90's needs, and
#: unchecked, BRA.U !UP1 at 2 was accepted (H100 hung at 6 and 7)
_GUARD_ARCHES_BELOW = frozenset((80, 89))
_SM_RE = re.compile(r"sm_(\d+)")


class GuardRecord(tuple):
    """One guard_spacing_records record with ``path``, its shortest short path's rows
    (``straight``: producer..reader)."""

    def __new__(cls, rec, path):
        self = super().__new__(cls, rec)
        self.path = tuple(path)
        return self

    @property
    def straight(self):
        return self.path == tuple(range(self[0], self[1] + 1))


def _guard_successors(j, texts, metas, a2i):
    """The rows the guard walk goes on to after row ``j``.  A CALL goes to its callee and
    its return site (a path through the callee only adds rows).  No branch latency is
    credited, so the stall sum stays the least issue distance."""
    from rsi_core.sass_text import may_fall_through, never_transfers
    n = len(texts)
    t, root = texts[j], metas[j][3]

    def target():
        m = BRANCH_TGT_RE.search(t)
        return a2i.get(int(m.group(1), 16)) if m else None
    if root not in _GUARD_WALK_ENDS or _never_runs(t):
        nxt = [j + 1]
    elif root in _GUARD_WALK_THROUGH:
        nxt = [j + 1]
        if root == "WARPSYNC" and ".COLLECTIVE" in t:
            nxt.append(target())
    elif root in _GUARD_WALK_BRANCHES:
        nxt = [] if never_transfers(t, root) else [target()]
        if may_fall_through(t, root):
            nxt.append(j + 1)
    elif root == "CALL":
        from verify_barriers import call_target
        nxt = [j + 1]
        if not never_transfers(t, root):
            nxt.append(call_target(t, a2i.get))
    else:
        nxt = [j + 1] if root in _GUARD_WALK_FALLS and may_fall_through(t, root) else []
    return [x for x in nxt if x is not None and 0 <= x < n]   # None: a target not in the rows


def _guard_walk(i, p, need_of, top, gap, texts, metas, a2i, rows):
    """The short reads of row ``i``'s write of predicate ``p``: one GuardRecord per
    reader at its shortest short path, over _guard_successors' edges (back edges
    included).  A path ends after ``top`` cycles or at an always-running overwrite."""
    import heapq
    every = rows is None
    f0 = every or i in rows
    start = ("start",)
    best, par, heap = {}, {}, []

    def push(x, f, cyc, parent):
        f = f or (not every and x in rows)
        if cyc < top and cyc < best.get((x, f), top):
            best[(x, f)] = cyc
            par[(x, f)] = parent
            heapq.heappush(heap, (cyc, x, f))
    for x in _guard_successors(i, texts, metas, a2i):
        push(x, f0, gap(i), start)
    found = {}
    while heap:
        cyc, j, f = heapq.heappop(heap)
        if best.get((j, f)) != cyc:
            continue
        need = need_of(j)
        if need is not None and cyc < need and f and (
                j not in found or cyc < found[j][0]):
            found[j] = (cyc, need, (j, f))
        if p in metas[j][1] and not guard_may_skip(texts[j]):
            continue
        nc = cyc + gap(j)
        for x in _guard_successors(j, texts, metas, a2i):
            push(x, f, nc, (j, f))
    out = []
    for j in sorted(found):
        cyc, need, st = found[j]
        path = []
        while st != start:
            path.append(st[0])
            st = par[st]
        path.append(i)
        out.append(GuardRecord((i, j, p, cyc, need), reversed(path)))
    return out


def guard_spacing_records(arch, texts, metas, stalls, wrtdb, rows=None,
                          ylds=None, addrs=None):
    """Guard reads closer to their predicate's producer than the guard law, for vector
    (P0-P6) and uniform (UP0-UP6) predicates.  Below the law the guard may read the old
    predicate (the tma_ring elect loop on sm_103a never ended).

    An operand read counts as a guard read for every root but a data reader (`BRA P1`,
    `VOTE.ANY R0, PT, P1`).  The walk goes through control rows that keep the
    stall sum a lower bound, along taken edges and into callees; a predicate written in a
    callee and read at the return site goes unchecked.  ``rows``: only reads whose path
    holds one of them (fill_partial's free rows).  With ``ylds`` each row counts its real
    issue gap."""
    from analyze_deps import effective_issue_gap
    sm = _SM_RE.match(str(arch or ""))
    if not (sm and (int(sm.group(1)) >= _GUARD_MIN_SM or int(sm.group(1)) in _GUARD_ARCHES_BELOW)):
        return []
    n = len(texts)
    a2i = {a: k for k, a in enumerate(addrs if addrs is not None
                                       else [16 * k for k in range(n)])}
    out = []

    def gap(k):
        return stalls[k] if ylds is None else \
            effective_issue_gap(stalls[k], ylds[k])
    ctl_memo = {}

    def control_read(j, p):
        # On the control-flow unit an operand decides the path, as a guard does
        root = metas[j][3]
        if root not in ctl_memo:
            from verify_barriers import _arch_pipe
            ctl_memo[root] = _arch_pipe(arch, root) == "pipe_cbu"
        return ctl_memo[root] and p in metas[j][0] and not _never_runs(texts[j])
    for i in range(n):
        root = metas[i][3]
        preds = sorted(str(r) for r in metas[i][1]
                       if PRED_RE.fullmatch(str(r)))
        if not preds:
            continue
        if wrtdb[i] != 7 or _never_runs(texts[i]) or not (
                root in GUARD_LAW_PRODUCERS
                or guard_law_floor(arch, metas[i][2] or root)
                is not None):
            continue
        need = guard_latency(arch, metas[i][2] or root)
        if need is None:
            continue
        for p in preds:
            def need_of(j, p=p, need=need):
                m = GUARD_TXT_RE.match(texts[j])
                read = (m and m.group(1) == p) or (
                    p in metas[j][0] and metas[j][3] not in GUARD_DATA_READERS)
                return need if read and not _never_runs(texts[j]) else None
            out.extend(_guard_walk(i, p, need_of, need, gap, texts, metas,
                                   a2i, rows))
    # ptxas never reads a UISETP / ULOP3 / UPLOP3 / UFSETP result below 11
    # as a guard (~86k) or 9 by a BRA.U (~216k); VOTEU never below 5 / 2.  H100: ULOP3 UP
    # -> BRA.U hung at 6 and 7, ran from 8.
    over = _UP_LAW_ARCH.get(_contract_arch(arch)) or {}
    for i in range(n):
        preds = sorted(str(r) for r in metas[i][1]
                       if _UPRED_RE.fullmatch(str(r)))
        if not preds:
            continue
        if wrtdb[i] != 7 or _never_runs(texts[i]):
            continue
        g_need, b_need, o_need = _up_law_of(over, metas[i][3])
        for p in preds:
            def need_of(j, p=p, g_need=g_need, b_need=b_need, o_need=o_need):
                if _never_runs(texts[j]):
                    return None
                m = UGUARD_TXT_RE.match(texts[j])
                if m and m.group(1) == p:
                    return g_need
                m = _BRAU_UP_RE.match(texts[j])
                if (m and m.group(1) == p) or control_read(j, p):
                    return b_need       # a BRA.U read, or any other control operand: BRA.U's
                return o_need if p in metas[j][0] else None   # data (UPLOP3, USEL...)
            out.extend(_guard_walk(i, p, need_of, max(g_need, b_need, o_need),
                                   gap, texts, metas, a2i, rows))
    return out

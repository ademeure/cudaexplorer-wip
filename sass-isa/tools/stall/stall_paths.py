"""Jump, call and loop-exit edges the path passes follow."""

import bisect
import collections

from stall_rows import BRANCHES, _conditional, _END_ROOTS, _INDIRECT, _never_runs
from stall_loops import loop_walk_bodies


def jump_edges(metas, texts, addrs):
    "The linear walks' jump edges ``(jumps, opaque)``, on sass_sched.cfg's conventions\n    (D99): ``jumps`` are the resolved branch and BSYNC-resume edges, ``opaque`` the rows\n    whose transfer may land anywhere."
    from verify_barriers import branch_target, bsync_pairs, collective_regions
    a2i = {a: k for k, a in enumerate(addrs)} if addrs is not None else {}
    # a hand-built meta may name a control root for a row that never transfers
    from analyze_deps import dead_transfer
    roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas, texts)]
    jumps, opaque, taken, anywhere = [], [], {}, set()
    # Opaque only where cfg names no row: resolved collectives read as opaque gave
    # millions of windows in 7,491 trainF kernels.  A backward label is opaque too.
    label, own = collective_regions(roots, texts, a2i.get)
    for k, lab in label.items():
        if lab is None or lab <= k:
            opaque.append(k)
        else:
            jumps.append((k, lab))
    for k, wl in own.items():
        if wl is None:
            opaque.append(k)
        else:
            jumps.extend((k, j) for j in wl)
    # a jump table with proven landings goes to those rows only; an opaque BRX gave a
    # switch a path to every row that no thread takes
    proven = _proven_landings(texts, roots, a2i)
    for k, root in enumerate(roots):
        if root.startswith(("BRX", "JMX")):
            tgts = proven.get(k)
        elif k in label or k in own or root not in BRANCHES:
            continue
        else:
            tgt = branch_target(texts[k] or "", a2i.get)
            tgts = None if tgt is None else (tgt,)
        if tgts is None:
            opaque.append(k)
            anywhere.add(k)
        else:
            jumps.extend((k, d) for d in tgts)
            taken[k] = tgts
    pairs = bsync_pairs(roots, texts, a2i.get, taken, anywhere)
    for k, (tgts, unresolved) in pairs.items():
        if unresolved:
            opaque.append(k)
        else:
            jumps.extend((k, t) for t in tgts)
    # a RET that may return where no CALL named here returns, and a register-target
    # CALL's callee, may land anywhere (sass_sched.cfg.unknown_transfers)
    if any(r in ("RET", "CALL") for r in roots):
        from sass_sched.cfg import unknown_transfers
        grid = (addrs if addrs is not None
                else [16 * k for k in range(len(roots))])
        unk = unknown_transfers(texts, grid, metas)
        opaque.extend(unk.rets)
        opaque.extend(unk.calls)
    return sorted(jumps), sorted(set(opaque))


def _proven_landings(texts, roots, a2i):
    """``{BRX row: (target rows)}``; empty without the package (every BRX opaque)."""
    if not a2i:
        return {}
    try:
        from sass_sched.cfg import proven_landings
    except ImportError:
        return {}
    return proven_landings(texts, roots, a2i)


#: roots no path falls through unless guarded (the callee walks)
_CALL_ENDS = ("EXIT", "RET", "KILL", "BRA", "JMP") + tuple(_INDIRECT) + ("JMXU",)


def _jump_targets(je):
    jt = {}
    for s, d in je[0]:
        jt.setdefault(s, []).append(d)
    return jt


def _falls(metas, texts, k):
    """Whether row k may fall through to k + 1."""
    return metas[k][3] not in _CALL_ENDS or _never_runs(texts[k]) or _conditional(texts[k])


def _reach(metas, texts, f, jt, also, opq):
    """The rows a walk from row ``f`` reaches over the jumps ``jt``, ``also`` and the
    fall-throughs, and whether one is opaque (may land on any row)."""
    n = len(metas)
    seen, stack, dark = set(), [f], False
    while stack:
        k = stack.pop()
        if k in seen or not 0 <= k < n:
            continue
        seen.add(k)
        dark = dark or k in opq
        stack.extend(jt.get(k, ()))
        stack.extend(also.get(k, ()))
        if _falls(metas, texts, k):
            stack.append(k + 1)
    return seen, dark


def call_edges(metas, texts, addrs, je):
    """The stall walks' CALL and RET edges (D100): ``(calls, rets)``.  A callee runs from
    its entry with the CALL's windows; a RET goes to the row after every CALL whose
    callee reaches it.  A CALL.ABS only falls through (another function).
    (== repair_schedule)"""
    from verify_barriers import call_target
    n = len(metas)
    a2i = {a: k for k, a in enumerate(addrs)} if addrs is not None else {}
    jt = _jump_targets(je)
    opq = frozenset(je[1])
    calls = []
    for k in range(n):
        if metas[k][3] != "CALL" or _never_runs(texts[k]):
            continue
        f = call_target(texts[k], a2i.get) if texts[k] else None
        if f is not None:
            calls.append((k, f))
    runs = [k for k in range(n)
            if metas[k][3] == "RET" and not _never_runs(texts[k])]
    if not runs or not calls:
        return calls, []
    reach, rets = {}, set()
    for k, f in calls:
        if k + 1 >= n:
            continue
        if f not in reach:
            # an opaque row may land on any row: every RET
            seen, dark = _reach(metas, texts, f, jt, {}, opq)
            reach[f] = set(runs) if dark else seen.intersection(runs)
        rets.update((r, k + 1) for r in reach[f])
    return calls, sorted(rets)


def running_edges(metas, texts, addrs):
    """``(je, calls, rets)``: jump_edges less the rows that never run (a JMXU row is
    opaque), and the CALL and RET edges over them; the control flow the stall walks and
    the LDGSTS fill rule follow."""
    je = jump_edges(metas, texts, addrs)
    jmxu = [k for k in range(len(metas)) if metas[k][3] == "JMXU"]
    runs = {k: not _never_runs(texts[k]) for k in {s for s, _d in je[0]}.union(je[1], jmxu)}
    je = ([(s, d) for s, d in je[0] if runs[s]],
          sorted(k for k in set(je[1]).union(jmxu) if runs[k]))
    calls, rets = call_edges(metas, texts, addrs, je)
    return je, calls, rets


def running_preds(metas, texts, addrs, landings=()):
    """``(preds, calls)``: ``preds[k]`` the rows that may issue just before row k, over
    running_edges, the fall-throughs and the opaque transfers, and ``calls`` running_edges'
    CALL edges; the backward control flow of the rules that check every path into a row (the
    LDGSTS fill rule, the TRY_ALLOC drain).  An opaque transfer lands at a block start ("any
    row" would refuse NVIDIA's jump-table kernels) and at each row of ``landings``, a BSYNC
    at its BSSY targets when every one resolves.  A jump table's proven landings are no
    opaque transfer (jump_edges)."""
    from analyze_deps import block_leaders
    from verify_barriers import branch_target
    n = len(texts)
    never = [_never_runs(t) for t in texts]
    je, calls, rets = running_edges(metas, texts, addrs)
    preds = [[] for _ in range(n)]
    for s_, d in je[0] + list(calls) + list(rets):
        if 0 <= d < n:
            preds[d].append(s_)
    for k in range(n - 1):
        if never[k] or metas[k][3] not in _END_ROOTS or _conditional(texts[k]):
            preds[k + 1].append(k)      # it falls through (a CALL returns)
    a2i = {ad: k for k, ad in enumerate(addrs)}
    bssy = [k for k in range(n) if metas[k][3] == "BSSY" and not never[k]]
    btg = [branch_target(texts[k] or "", a2i.get) for k in bssy]
    lead = sorted(set(block_leaders(texts, metas, addrs)) | {0})
    for o in sorted(set(je[1])):
        tg = set(btg) if metas[o][3] == "BSYNC" and btg and None not in btg else \
            set(lead).union(landings)
        for d in tg:
            if 0 <= d < n:
                preds[d].append(o)
    return preds, calls


#: callee_filters' budget in entries times rows (1,600 entries into one tail took 1.8 s)
CALLEE_BUDGET = 2_000_000


def callee_filters(metas, texts, je, calls, rets):
    """What the CALL and RET edges carry (D100): ``{(source, target): (tag, set)}``.  A
    return site takes only the callee body's own producers ("rows"): a window opened
    before the CALL reaches it by the fall-through on a shorter path with no less
    cover.  A CALL carries into the callee only the registers its body touches ("regs").
    No filter when the body has an opaque branch or is entered other than by a CALL.
    (verify_kernel, repair_schedule)"""
    n = len(metas)
    if not calls or len({f for _k, f in calls}) * n > CALLEE_BUDGET:
        # past the budget every edge carries all its windows (coarser, sound)
        return {}
    jt = _jump_targets(je)
    opq = frozenset(je[1])
    ctg, via = {}, {}
    for k, f in calls:
        ctg.setdefault(k, []).append(f)
        via.setdefault(k + 1, []).append(f)
    body = {}

    def _body(f):
        if f in body:
            return body[f]
        seen, dark = _reach(metas, texts, f, jt, ctg, opq)
        rows = frozenset(seen)
        regs = set()
        for k in rows:
            regs.update(metas[k][0])
            regs.update(metas[k][1])
        closed = not dark and 0 not in rows and not any(
            k - 1 >= 0 and k - 1 not in rows and _falls(metas, texts, k - 1)
            for k in rows) and not any(
            d in rows and s not in rows for s, d in je[0])
        # one filter object per body: edge_windows caches by it
        body[f] = (rows, not dark, closed, ("rows", rows),
                   ("regs", frozenset(regs)))
        return body[f]

    out = {}
    for r, s in rets:
        fs = via.get(s, ())
        if len(fs) == 1:
            rows, _lit, closed, by_rows, _by_regs = _body(fs[0])
            if closed and r in rows:
                out[(r, s)] = by_rows
    open_ret = {r for r, s in rets if (r, s) not in out}
    for k, f in calls:
        rows, lit, _closed, _by_rows, by_regs = _body(f)
        if lit and not open_ret.intersection(rows):
            out[(k, f)] = by_regs
    return out


PathEdges = collections.namedtuple("PathEdges",
                                   "je fwd back opq ends src flt")
PathEdges.__doc__ = """The stall walks' path edges (D100 / D101), from ``path_edges``:
  je    jump_edges' (jumps, opaque) plus the CALL and RET edges, less the rows
        that never run: the edges D88's cover rule (reenter_row) walks
  fwd   {source: [targets]} of every forward edge
  back  {source: [targets]} of every backward edge the walks carry: every
        loop the loop-carried walk does not take (D108), and those loop_exits
        names; a loop it takes carries only the outside readers (D125)
  opq   rows whose next row may be any row
  ends  rows no path falls through
  src   every row with a fwd, back or opq edge
  flt   {(source, target): (tag, set)}: what a CALL, RET or outer-reader back
        edge carries (callee_filters, outer_reader_edges)"""


def path_edges(metas, texts, addrs):
    """The stall walks' path edges: each window is timed by its shortest path over them
    (D101), and a CALL clears nothing (D100).  (== repair_schedule)"""
    import barrier_flow
    from analyze_deps import metas_key
    from sass_sched.cfg import context_key
    def copy(pe):
        return PathEdges((list(pe.je[0]), list(pe.je[1])),
                         {k: list(v) for k, v in pe.fwd.items()},
                         {k: list(v) for k, v in pe.back.items()},
                         pe.opq, pe.ends, pe.src, dict(pe.flt))
    return barrier_flow.kept(
        lambda: ('stall_path_edges', metas_key(metas), tuple(texts),
                 None if addrs is None else tuple(addrs), context_key()),
        lambda: _path_edges(metas, texts, addrs), copy)


def _path_edges(metas, texts, addrs):
    n = len(metas)
    je, calls, rets = running_edges(metas, texts, addrs)
    ends = frozenset(k for k in range(n)
                     if metas[k][3] in _END_ROOTS
                     and not _conditional(texts[k]))
    fwd, back, loops = {}, {}, []
    edges = je[0] + list(calls) + list(rets)
    for k, (s, d) in enumerate(edges):
        if d > s + 1 or (d == s + 1 and s in ends):
            fwd.setdefault(s, []).append(d)
        elif d <= s and (k >= len(je[0]) or metas[s][3] == "BSYNC" or metas[s][3] in _INDIRECT):
            # a CALL / RET edge, a BSYNC resume or a jump-table landing above it: always carried
            back.setdefault(s, []).append(d)
        elif d <= s:
            loops.append((s, d))
    opq = frozenset(je[1])
    own = (frozenset((b, h) for h, b in loop_walk_bodies(metas, texts, addrs))
           if loops else frozenset())
    carried = carried_back_edges(loops, edges, opq, own)
    for s, d in carried:
        back.setdefault(s, []).append(d)
    flt = callee_filters(metas, texts, je, calls, rets)
    # D125: a loop the loop walk takes keeps its back edge for the outside readers alone
    for s, d in outer_reader_edges(loops, carried, own):
        back.setdefault(s, []).append(d)
        flt[(s, d)] = ("outer", frozenset(range(d, s + 1)))
    return PathEdges((edges, sorted(opq)),
                     fwd, back, opq, ends,
                     frozenset(fwd).union(back, opq), flt)


def outer_reader_edges(loops, carried, own):
    """The back edges of the loops the loop-carried walk takes that the straight-line
    walks carry for the earlier readers from outside the body alone (D95, D125): a
    guarded write's next run finds such a reader an earlier reader, whose floor may be
    higher (`LDS R6, [R8] ; @P1 IADD3 R8, R8, R2 ; @P2 BRA` passed at 3 against 8)."""
    got = frozenset(carried)
    return sorted(e for e in loops if e in own and e not in got)


def carried_back_edges(loops, edges, opq, own):
    """The loop back edges the straight-line walks carry: every loop the loop walk does
    not take (D108, no cover across the back edge), and of the others those loop_exits
    names.  A branch to itself (ptxas's `BRA` after the last EXIT) is no loop."""
    got = set(e for e in loops if e not in own and e[0] != e[1])
    got.update(loop_exits([e for e in loops if e in own], edges, opq))
    return sorted(got)


def loop_exits(loops, edges, opq):
    """The back edges of ``loops`` the walks carry: a loop left from inside (a path
    around the back edge may then be the shortest past the exit, D101), or entered below
    its head (`HMMA ; BRA` into a loop whose head reads the result passed).  A loop
    entered at its head and left by its own fall-through is the loop walk's."""
    out = sorted((s, d) for s, d in edges)
    out += [(o, None) for o in opq]
    out.sort(key=lambda e: e[0])
    srcs = [e[0] for e in out]
    into = sorted((d, s) for s, d in edges)
    dsts = [e[0] for e in into]
    got = []
    for s, h in loops:
        lo, hi = bisect.bisect_left(srcs, h), bisect.bisect_right(srcs, s)
        lo2, hi2 = bisect.bisect_right(dsts, h), bisect.bisect_right(dsts, s)
        if any(t is None or t < h or t > s for _k, t in out[lo:hi]) or \
                any(x < h or x > s for _d, x in into[lo2:hi2]):
            got.append((s, h))
    return got

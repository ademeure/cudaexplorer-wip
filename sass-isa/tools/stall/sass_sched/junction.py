"""The smallest delay at a deletion junction, on the surviving schedule's timeline."""
from collections import Counter

import analyze_deps
from analyze_deps import metas_key
import guard_law
import law_windows
import tryalloc_drain
import contract_guard
import stall_loops
import stall_paths
import barrier_flow
import sass_rw
import silicon_rules
import query_reads
import predict_stall
import verify_schedule
from rsi_core import identity
from stall_rows import focus_row, unpruned_windows, probe_coverage, source_window
from mine_floors_strict import full_sig
from . import fast
from .padding import _guard_rows


_ANSWER_FIRST_RUNNING = object()
_ANSWER_REPEAT = object()


def required_stall(engine, texts, his, row, addrs):
    """Solve every floor whose path crosses ``row`` while all other stalls stay fixed.

    The floor walk is the fill's walk, including NVIDIA's contract and the active
    lowering's law tables. Scoreboard-covered reads contribute no fixed latency.
    A path may cross the junction more than once, so count its occurrences.
    """
    if not 0 <= row < len(texts) - 1 or len(texts) != len(his):
        raise ValueError("a junction needs a predecessor and a surviving successor")
    controls = analyze_deps.decode_ctrls(his)
    key = (tuple(texts), controls, row, tuple(addrs))
    return _kept(engine, 'answer', key, lambda: _solve(engine, texts, his, row, addrs, controls))


def recorded_walks(engine, texts, his, addrs):
    """The rows whose stall some walk counts between the producer and consumer of a window the
    words record as short, in any family the fill checks: a row that walk leaves for another row
    still on it, so a consumer only when the walk comes back to it. (An issue-floor break also
    charges its consumer's own stall, so that record charges the consumer's junction, whose own solve
    sees it.) Such a record holds its pair's shortest path,
    so a short path through one of these rows could hide behind it: required_stall may lower
    only a junction outside them. Lowering one of those shortens only paths through it, which
    its own solve sees, so the words' records are the only ones a later solve could miss.
    Every walk is over-approximated: law_graph's opaque rows (every CALL, RET, BPT and jump table,
    and every transfer the CFG cannot follow) may go to any row, which costs stalls where a proven
    landing or callee would do."""
    a2i = {a: i for i, a in enumerate(addrs)}
    n = len(texts)
    records = engine.spacing_records(texts, his, addrs)
    metas = records['metas']
    graph = law_windows.law_graph(texts, addrs, metas)
    if graph is None:
        return frozenset(range(n))
    pairs = [(r[0], a2i.get(h.addr)) for h, r in zip(records['hazards'], records['routes'])]
    pairs += [(g.path[0], g.path[-1]) for g in records['guards']]
    pairs += [(rec[7], a2i.get(rec[1])) for rec in (*records['opaque'], *records['laws'])]
    return _walked_rows(graph[0], graph[2], pairs, n)


def _walked_rows(succ, opaque, pairs, n):
    """The rows k with p ->* k ->+ c for a pair (p, c) of ``pairs`` on the graph ``succ`` (each row's
    successors), where each ``opaque`` row goes to every row: those a walk from p leaves for a row
    still on its way to c. Every row when a pair names a row the graph lacks (None). Each strongly
    connected component's reach, both ways, is found once as a bit set, so the graph is walked once
    rather than twice per pair (z0's 800 records walked its 9,747 rows for 26 s)."""
    pairs = set(pairs)
    if any(p is None or c is None for p, c in pairs):
        return frozenset(range(n))
    succ = [list(s) for s in succ]
    for k in opaque:
        succ[k] = list(range(n))
    comp, comps = _components(succ, n)
    fwd = [0] * len(comps)       # the rows each component reaches, its own included
    for cid, members in enumerate(comps):    # sinks first, so every successor's is done
        bits, out = 0, set()
        for v in members:
            bits |= 1 << v
            out.update(comp[w] for w in succ[v])
        out.discard(cid)
        for cw in out:
            bits |= fwd[cw]
        fwd[cid] = bits
    cpred = [set() for _ in comps]
    for v in range(n):
        for w in succ[v]:
            if comp[w] != comp[v]:
                cpred[comp[w]].add(comp[v])
    bwd = [0] * len(comps)       # the rows that reach each component, its own included
    for cid in reversed(range(len(comps))):  # sources first
        bits = 0
        for v in comps[cid]:
            bits |= 1 << v
        for cp in cpred[cid]:
            bits |= bwd[cp]
        bwd[cid] = bits
    walked = 0
    for p, c in pairs:
        # k ->+ c: every row that reaches c, and c itself only when a cycle goes through it
        b = bwd[comp[c]]
        if len(comps[comp[c]]) == 1 and c not in succ[c]:
            b &= ~(1 << c)
        walked |= fwd[comp[p]] & b
    return frozenset(k for k in range(n) if walked >> k & 1)


def _components(succ, n):
    """Tarjan's strongly connected components of ``succ``, without recursion: (each row's component,
    the components' rows, sinks first)."""
    index, low = [-1] * n, [0] * n
    on, comp = [False] * n, [-1] * n
    comps, stack = [], []
    counter = 0
    for root in range(n):
        if index[root] >= 0:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on[root] = True
        work = [(root, iter(succ[root]))]
        while work:
            v, it = work[-1]
            for w in it:
                if index[w] < 0:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on[w] = True
                    work.append((w, iter(succ[w])))
                    break
                if on[w] and index[w] < low[v]:
                    low[v] = index[w]
            else:
                work.pop()
                if work and low[v] < low[work[-1][0]]:
                    low[work[-1][0]] = low[v]
                if low[v] == index[v]:
                    members = []
                    while True:
                        w = stack.pop()
                        on[w] = False
                        comp[w] = len(comps)
                        members.append(w)
                        if w == v:
                            break
                    comps.append(members)
    return comp, comps


def _kept(engine, kind, key, compute):
    """Share only within one engine-call scope, with every observed file read still current."""
    if (getattr(engine, 'unsafe', None) is not None or predict_stall._call_state().REASONS
            or verify_schedule.EDGE_SINK is not None):
        return compute()
    floors = engine._verify_chain()
    memo = barrier_flow.scoped_memo(lambda: ('junction', engine, kind,
        query_reads.owner_key(floors), barrier_flow._Snap((silicon_rules.data(),)),
        sass_rw.rw_generation()))
    if kind == 'answer' and key not in memo:
        # A new numeric context usually runs once. Record its receipts only
        # when a second encounter makes future answer reuse worthwhile.
        if len(memo) >= 64:
            memo.pop(next(iter(memo)))
        memo[key] = _ANSWER_FIRST_RUNNING
        succeeded = False
        try:
            answer = compute()
            succeeded = True
            return answer
        finally:
            if memo.get(key) is _ANSWER_FIRST_RUNNING:
                if succeeded:
                    memo[key] = _ANSWER_REPEAT
                else:
                    memo.pop(key, None)
    hit = memo.get(key)
    if hit is _ANSWER_FIRST_RUNNING:
        return compute()
    if hit is _ANSWER_REPEAT:
        hit = None
    if hit is not None and hit[1].current() and query_reads.current(hit[2]):
        import os
        if os.environ.get('SASS_SCHED_SHARE_CHECK') == '1' and compute() != hit[0]:
            raise barrier_flow.KeptAnswerDiffers('a cached junction answer differs from a fresh solve')
        identity.note_reads(hit[1])
        query_reads.note(hit[2])
        return hit[0]
    with identity.reading() as reading, query_reads.recording() as queries:
        answer = compute()
    reads = reading.capture()
    if reads is not None:
        if len(memo) >= 64:
            memo.pop(next(iter(memo)))
        memo[key] = answer, reads, queries
    return answer


def _solve(engine, texts, his, row, addrs, controls=None, *, bounded=True):
    def analyze():
        analyze_deps.refuse_guessed_rw(texts, arch=engine.arch)
        metas = analyze_deps.refine_metas(texts, analyze_deps.classify_rows_cached(texts))
        fsig = [full_sig(t) for t in texts]
        return analyze_deps.FrozenMetas(metas), fsig
    metas, fsig = barrier_flow.kept(lambda: ('junction_rows', engine.arch, tuple(texts)),
                                   analyze, lambda value: value)
    ctrls = [list(c) for c in (controls if controls is not None else
                             analyze_deps.decode_ctrls(his))]
    stalls = [c[0] for c in ctrls]
    a2i = {a: i for i, a in enumerate(addrs)}
    need = 1
    static = _static_paths(engine, texts, metas, ctrls, addrs, row)
    window = None
    if bounded and verify_schedule._MemoChain.fits(engine._verify_chain(), None) and engine.unsafe is None:
        from junction_window import prepare
        try:
            window = prepare(engine, texts, ctrls, row, addrs, metas, fsig)
        except Exception:
            # Eligibility introduces no refusal; the complete walk remains authoritative.
            window = None
    if static:
        constraints = fast.set_wait_constraints(texts, ctrls)
    else:
        with focus_row(row), unpruned_windows(), source_window(window):
            constraints, _bodies = fast.constraints(engine.arch, texts, his, addrs, metas, fsig,
                                                   engine._verify_chain(), ctrls=ctrls)
    wait_need = 1
    for floor, path in constraints:
        counts = Counter(path)
        if counts[row]:
            other = sum(stalls[k] * count for k, count in counts.items() if k != row)
            wait_need = max(wait_need, (floor - other + counts[row] - 1) // counts[row])
    if not static:
        need = wait_need
    # Re-walk the pinned timeline after every raise. Only the junction is
    # minimized; making unrelated rows shorter invents other hazards.
    graph = None
    first = True
    while True:
        stalls[row] = need
        ylds = [c[1] for c in ctrls]
        if need >= 12:
            ylds[row] = 0
        def verify():
            routes = []
            with focus_row(row, check_spacing=True), unpruned_windows(), probe_coverage(static), source_window(window):
                hazards = engine._verify_impl(texts, his, stalls, ylds, addrs, metas=metas,
                                              fsig=fsig, routes=routes, rows_checked=True,
                                              decoded_ctrls=ctrls)
            return hazards, routes
        hazards, routes = verify() if first or not static else ([], [])
        first = False


        raised = max(need, wait_need)

        def absorb(path, spacing, floor, *, effective=False):
            nonlocal raised
            count = path.count(row)
            if count and floor > spacing:
                current = analyze_deps.effective_issue_gap(need, ylds[row]) if effective else need
                raised = max(raised, current + (floor - spacing + count - 1) // count)

        for hazard, (p, route) in zip(hazards, routes):
            c = a2i.get(hazard.addr)
            if p is None or c is None:
                continue
            include_final = (hazard.kind == 'bar'
                             and hazard.spacing == sum(stalls[p:c + 1]))
            spacing = hazard.spacing
            if route is not None:
                path = contract_guard.route_rows(p, route, c)
            elif hazard.kind.endswith('-loop'):
                bodies = [hb for hb in stall_loops.loop_walk_bodies(metas, texts, addrs)
                          if hb[0] <= c <= p <= hb[1]]
                if not bodies:
                    raise ValueError('junction_model: unresolved loop latency path')
                h, b = min(bodies, key=lambda hb: hb[1] - hb[0])
                path = list(range(p, b + 1)) + list(range(h, c))
                if row in path:
                    # Verify measured the shortest wrap, which can skip this
                    # row and stay short after every raise. Each loop
                    # leg runs forward. Remove just the edges over the row
                    # and measure the shortest wrap that actually pays for it.
                    targets = stall_loops.loop_targets(h, b, metas, texts, addrs)
                    through = {j: t for j, t in targets.items() if not j < row < t}
                    if len(through) != len(targets):
                        prefix, suffix, _ = stall_loops.loop_min_paths(
                            h, b, stalls, metas, texts, addrs, through)
                        spacing = suffix[p] + prefix[c]
            elif hazard.kind == tryalloc_drain.ALLOC_DRAIN:
                continue  # Its path and effective issue gaps are read below.
            else:
                # Issue-floor breaks pay the floor through the transfer itself.
                end = c + int(include_final)
                path = list(range(p, end))
            if not hazard.kind.endswith('-loop') and spacing != sum(stalls[k] for k in path):
                # A contract record can describe the union of several CFG paths,
                # while its spacing belongs to the shortest one, which may bypass
                # this junction. Only a path through the junction can constrain it.
                if graph is None:
                    graph = law_windows.law_graph(texts, addrs, metas)
                if graph is None:
                    raise ValueError('junction_model: unresolved dependency path')
                def killed(k):
                    return (hazard.kind == 'raw' and k not in (p, c)
                            and hazard.reg in metas[k][1]
                            and not fast.guard_may_skip(texts[k]))
                path = _shortest_path(graph[0], stalls, p, c, through=row, killed=killed)
                if path is None:
                    continue
                if not include_final:
                    path = path[:-1]
                spacing = sum(stalls[k] for k in path)
            absorb(path, spacing, hazard.floor)
        for rec in guard_law.guard_spacing_records(
                engine.arch, texts, metas, stalls, [c[2] for c in ctrls],
                rows={row}, ylds=ylds, addrs=addrs):
            path = _guard_rows(rec)
            absorb(path, rec[3], rec[4], effective=True)
        for rec in tryalloc_drain.alloc_drain_records(
                engine.arch, texts, metas, stalls, ylds, [c[2] for c in ctrls],
                addrs, fsig, rows={row}):
            absorb(list(rec.path[:-1]), rec[5], rec[6], effective=True)
        pc = engine._law_ctrls(his, stalls, ylds, decoded=ctrls)
        for rec in law_windows.law_opaque_records(engine.arch, texts, metas, stalls, pc, fsig, addrs):
            p, c = rec[7], a2i.get(rec[1])
            if p is not None and c is not None:
                if graph is None:
                    graph = law_windows.law_graph(texts, addrs, metas)
                if graph is None:
                    raise ValueError('junction_model: unresolved opaque latency path')
                path = _shortest_path(graph[0], stalls, p, c, through=row)
                if path is not None:
                    absorb(path, sum(stalls[k] for k in path), rec[6])
        if raised == need:
            if window is not None and not window.current(engine._verify_chain()):
                return _solve(engine, texts, his, row, addrs, controls, bounded=False)
            return int(need)
        need = raised


def _shortest_path(edges, stalls, start, end, *, through=None, killed=None):
    """The shortest route through a junction, including the final row."""
    import heapq
    todo = [(0, start, through is None or start == through, ())]
    seen = set()
    while todo:
        distance, row, passed, path = heapq.heappop(todo)
        if (row, passed) in seen or (killed is not None and killed(row)):
            continue
        seen.add((row, passed))
        path = (*path, row)
        if row == end:
            if passed:
                return list(path)
            continue
        for succ in edges[row]:
            heapq.heappush(todo, (distance + stalls[row], succ, passed or succ == through, path))
    return None


def _static_paths(engine, texts, metas, ctrls, addrs, row):
    """Whether every charged stall-walk path is a fixed straight span.

    Opaque transfers keep their global consumers; their charged path ends at
    the transfer itself. A resolved join or loop needs the ordinary re-walk.
    With positive stalls, pinning other rows can only lengthen a probe span.
    Holding its two-cycle coverage at the probe preserves every binding floor;
    spans the longer timeline prunes already meet their floors.
    """
    if (not verify_schedule._MemoChain.fits(engine._verify_chain(), None)
            or getattr(engine, 'unsafe', None) is not None):
        return False
    from . import cfg
    def shape():
        pe = stall_paths.path_edges(metas, texts, addrs)
        return (not pe.fwd and not pe.back
                and not stall_loops.loop_walk_bodies(metas, texts, addrs)), pe.ends
    fixed, ends = barrier_flow.kept(lambda: ('junction_paths', tuple(texts), tuple(addrs),
        metas_key(metas), cfg.context_key()),
        shape, lambda value: value)
    if not fixed:
        return False
    last_exit = max((k for k in ends if metas[k][3] == 'EXIT'), default=-1)
    empty_tail = row < last_exit and all(
        not metas[k][0] and not metas[k][1] and ctrls[k][2:5] == [7, 7, 0]
        for k in range(last_exit + 1, len(texts)))
    return all(c[0] > 0 or k == row or (empty_tail and k > last_exit)
               for k, c in enumerate(ctrls))

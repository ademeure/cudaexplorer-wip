"""T1, the hazard surface (the junction design's Stage 4): every spacing record of a function's
words as they stand, each with the rows that time it. The walks that make the records stay in
their own modules; this one composes them and is the one place a record's path is decided."""

from __future__ import annotations

import dataclasses
import heapq
from typing import NamedTuple, Optional

import barrier_flow
import contract_guard
import guard_law
import law_windows
import ldgsts_fill
import stall_loops
import tryalloc_drain
import verify_schedule
from analyze_deps import classify_cached, decode_ctrl, metas_key, refine_metas
from mine_floors_strict import full_sig
from rsi_core.sass_text import guard_may_skip
from stall_rows import (FOCUS_CHECK_SPACING, FOCUS_ROW, PROBE_COVERAGE, SOURCE_WINDOW,
                        UNPRUNED_WINDOWS)

from .padding import _guard_rows
from .results import Hazard

#: the walks a surface composes, in the order it lists their records
VERIFY, DRAIN, GUARD, OPAQUE, LAW = "verify", "drain", "guard", "opaque", "law"
#: every record once, since LAW holds the OPAQUE windows too
SURFACE = (VERIFY, DRAIN, GUARD, LAW)
#: what a path's rows add up to: their stalls, as verify_kernel counts them, or their effective
#: issue gaps (analyze_deps.effective_issue_gap), as the guard law and the drain count them
STALL, ISSUE = "stall", "issue"
#: the default ``floors``: the verifier's own chain (Scheduler._verify_chain)
CHAIN = "chain"


class Spacing(NamedTuple):
    """One record of a surface. ``path`` holds the rows whose stalls or issue gaps (``unit``) time
    it, in walk order, and a row may repeat on a route around a loop. It is None when no path is
    known (a record without a producer row, or a loop-carried pair outside every body the walks
    model), so no row can be ruled out of it. ``raw`` is the walk's own record."""
    family: str
    kind: str
    producer: Optional[int]
    consumer: Optional[int]
    reg: str
    spacing: int
    floor: int
    path: Optional[tuple]
    unit: str
    hazard: Hazard
    raw: tuple

    @property
    def route(self):
        """verify_kernel's route, when the CFG's edges shorten the window."""
        return self.raw[8] if self.family == VERIFY else None


class Surface(list):
    """A surface's records, with the refined metas, full signatures and control fields the walks
    read."""

    def __init__(self, records=(), metas=None, fsig=None, ctrls=None):
        super().__init__(records)
        self.metas, self.fsig, self.ctrls = metas, fsig, ctrls


def controls(his, stalls=None, ylds=None, wrtdb=None, readb=None, watdb=None, *, decoded=None):
    """Each row's control fields (stall, yield, wrtdb, readb, watdb, reuse) as a list, decoded from
    its high word, with each field given replacing the decoded one."""
    ctrls = [list(c) for c in (decoded if decoded is not None else (decode_ctrl(h) for h in his))]
    # indexed, so a field shorter than the rows refuses (IndexError) instead of leaving rows decoded
    n = len(stalls) if stalls is not None else len(ctrls)
    for k, field in enumerate((stalls, ylds, wrtdb, readb, watdb)):
        if field is not None:
            for i in range(n):
                ctrls[i][k] = field[i]
    return ctrls


def verify_path(rec, c, stalls, bodies):
    """The rows a verify_kernel record, carrying its producer row and route, is timed on. That is
    the route's rows when the CFG's edges shorten the window, and for a loop-carried pair
    the wrap through the body of ``bodies`` that holds it. Single-block bodies never overlap, so
    that body is the only one. Otherwise it is the straight rows from the producer up to the
    consumer ``c``, and an issue-floor break (``bar``) also counts the consumer when its spacing
    does."""
    p, route = rec[7], rec[8]
    if p is None or c is None:
        return None
    if route is not None:
        return tuple(contract_guard.route_rows(p, route, c))
    if rec[0].endswith("-loop"):
        body = next(((h, b) for h, b in bodies() if h <= c <= p <= b), None)
        return None if body is None else tuple(range(p, body[1] + 1)) + tuple(range(body[0], c))
    return tuple(range(p, c + (rec[0] == "bar" and rec[5] == sum(stalls[p:c + 1]))))


def _through(edges, stalls, p, c, rows, final, killed):
    """The shortest path from ``p`` to ``c`` on ``edges`` that counts the stall of a row in
    ``rows`` (the consumer's own only with ``final``), as (the rows it counts, their stall sum).
    A ``killed`` row ends every path through it. None when no such path exists."""
    todo, seen = [(0, p, False, ())], set()
    while todo:
        d, k, crossed, path = heapq.heappop(todo)
        if (k, crossed) in seen or (killed is not None and killed(k)):
            continue
        seen.add((k, crossed))
        pays = k != c or final
        crossed = crossed or (pays and k in rows)
        path = path + (k,) if pays else path
        if k == c:
            if crossed:
                return path, d + (stalls[k] if final else 0)
            continue
        for q in edges[k]:
            heapq.heappush(todo, (d + stalls[k], q, crossed, path))
    return None


def spacings(family, raws, *, texts, addrs, stalls, metas, fsig, rows=None, touching=False):
    """``raws``, the records the ``family`` walk made, as Spacing records. With ``rows`` only the
    records whose path crosses one of them are kept, or with ``touching`` also those whose
    consumer is one. Without ``touching`` a law window's path is its shortest one through them on
    law_windows.law_graph, and the window is kept when that path is short."""
    a2i = {a: i for i, a in enumerate(addrs)}
    kept, graph, loops = [], [], []

    def bodies():
        # one scan of the loop bodies per walk, not one per loop-carried record
        if not loops:
            loops.append(stall_loops.loop_walk_bodies(metas, texts, addrs))
        return loops[0]

    for raw in raws:
        if family == GUARD:
            p, c = raw[0], raw[1]
            hazard = Hazard("guard", addrs[c], fsig[p], fsig[c], raw[2], raw[3], raw[4])
        else:
            p, c = raw[7], a2i.get(raw[1])
            hazard = Hazard(*raw[:7])
        unit = ISSUE if family in (GUARD, DRAIN) else STALL
        if family == VERIFY:
            path = verify_path(raw, c, stalls, bodies)
        elif family == DRAIN:
            path = tuple(raw.path[:-1])
        elif family == GUARD:
            path = tuple(_guard_rows(raw))
        else:
            # a window still open at an opaque row counts that row's own stall (law_windows)
            final = family == OPAQUE or raw[4] == ""
            path = (tuple(range(p, c + final))
                    if p is not None and c is not None and 0 <= p < c else None)
            if rows is not None and not touching:
                if not graph:
                    graph.append(law_windows.law_graph(texts, addrs, metas))
                if graph[0] is None or p is None or c is None:
                    path = None     # no graph to walk: no row is ruled out
                else:
                    killed = None if final or raw[0] != law_windows.LAW_WINDOW else (
                        lambda k, raw=raw, p=p, c=c: k not in (p, c) and raw[4] in metas[k][1]
                        and not guard_may_skip(texts[k]))
                    hit = _through(graph[0][0], stalls, p, c, rows, final, killed)
                    if hit is None or hit[1] >= hazard.floor:
                        continue
                    path, hazard = hit[0], dataclasses.replace(hazard, spacing=hit[1])
        if rows is not None and not (rows and (
                path is None or not rows.isdisjoint(path) or (touching and c in rows))):
            continue
        kept.append(Spacing(family, hazard.kind, p, c, hazard.reg, hazard.spacing, hazard.floor,
                            path, unit, hazard, raw))
    return kept


def _verify_records(arch, metas, addrs, stalls, ctrls, fsig, chain, texts, ldgsts):
    """verify_kernel's records of a whole kernel, with producers, routes and NVIDIA's contract,
    kept for the share scope (barrier_flow.kept): an apply walks the same words again, the fill
    gate in two attempts, the junction settle's check after its walks. The key holds the
    arguments and what the walk reads beyond them that can change inside the scope: the
    floors (verify_schedule.floor_key, which keeps nothing while floor queries are recorded),
    the CFG's landings and traps and the walk options; kept adds the environment, the
    dependency catalog, the predictor policy's flags and the classifier's tables. A focused,
    windowed or probing walk, a ledger, a chain that is not stock (_MemoChain.fits), or a part
    that cannot be read keeps nothing."""
    def key():
        try:
            # imported here, so the package imports without the CFG module (test_barrier_merge); a
            # missing one keeps nothing, and one that imports later is read from then on
            from . import cfg
            if (FOCUS_ROW.get() is not None or SOURCE_WINDOW.get() is not None
                    or PROBE_COVERAGE.get() or verify_schedule.EDGE_SINK is not None
                    or not verify_schedule._MemoChain.fits(chain, getattr(chain, "unsafe", None))):
                return None
            floors = verify_schedule.floor_key(chain, arch)
            if floors is None:
                return None
            seq = barrier_flow._seq
            return ("verify_kernel", arch, metas_key(metas), seq(addrs), seq(stalls),
                    tuple(tuple(c) for c in ctrls), seq(fsig), seq(texts), ldgsts,
                    UNPRUNED_WINDOWS.get(), FOCUS_CHECK_SPACING.get(), cfg.context_key()) + floors
        except Exception:  # noqa: BLE001 - an unreadable part keeps nothing
            return None
    return barrier_flow.kept(key, lambda: verify_schedule.verify_kernel(
        arch, metas, addrs, stalls, ctrls, fsig, chain, texts, with_prod=True, with_route=True,
        ldgsts_fill=ldgsts, contract_guard=True), list)


def hazard_surface(engine, texts, his, addrs=None, *, rows=None, touching=False,
                   families=SURFACE, stalls=None, ylds=None, wrtdb=None, readb=None, watdb=None,
                   ctrls=None, metas=None, fsig=None, floors=CHAIN, arch=None, rows_checked=False):
    """The records of ``families`` on ``texts`` under ``engine``, family by family, with their
    paths, narrowed by ``rows`` and ``touching`` (``spacings``; the guard law and the drain walk
    only the windows those rows touch). The walks read ``his``'s control fields, each field given
    replacing its own. ``ctrls`` gives them all at once, beside the ``stalls``, ``ylds`` and
    ``wrtdb`` the paths, the guard law and the drain read. ``floors`` is the chain verify_kernel walks, and with None
    only the LDGSTS fill rule stands (exact mode's fill). ``arch`` is the spelling the walks get
    (the verifier passes its tables' own)."""
    n = len(texts)
    addrs = list(addrs) if addrs is not None else [16 * i for i in range(n)]
    if ctrls is None:
        ctrls = controls(his, stalls, ylds, wrtdb, readb, watdb)
    stalls = [c[0] for c in ctrls] if stalls is None else stalls
    ylds = [c[1] for c in ctrls] if ylds is None else ylds
    wr = [c[2] for c in ctrls] if wrtdb is None else wrtdb
    if not rows_checked:
        metas = refine_metas(texts, metas if metas is not None else [classify_cached(t) for t in texts])
    fsig = fsig if fsig is not None else [full_sig(t) for t in texts]
    arch = arch or engine.arch
    rows = None if rows is None else frozenset(rows)
    out = Surface(metas=metas, fsig=fsig, ctrls=ctrls)
    for family in families:
        if family == VERIFY:
            chain = engine._verify_chain() if floors is CHAIN else floors
            if chain is not None:
                raws = _verify_records(arch, metas, addrs, stalls, ctrls, fsig, chain, texts,
                                       engine._ldgsts_fill())
            else:
                raws = [r + (None, None) for r in ldgsts_fill.ldgsts_fill_records(
                    arch, texts, addrs, fsig)] if engine._ldgsts_fill() else []
        elif family == DRAIN:
            raws = tryalloc_drain.alloc_drain_records(arch, texts, metas, stalls, ylds, wr, addrs,
                                                      fsig, rows=rows)
        elif family == GUARD:
            raws = guard_law.guard_spacing_records(arch, texts, metas, stalls, wr, rows=rows,
                                                   ylds=ylds, addrs=addrs)
        elif family == OPAQUE:
            raws = law_windows.law_opaque_records(arch, texts, metas, stalls,
                                                  [list(c) for c in ctrls], fsig, addrs)
        elif family == LAW:
            # hardware mode's timed HMMA source registers replace the HMMA class law
            unsafe = getattr(engine, "unsafe", None)
            # exact mode needs no floor artifact, so the chain loads only when a law window exists
            raws = law_windows.law_window_records(
                arch, texts, metas, stalls, [list(c) for c in ctrls], fsig, engine._verify_chain(),
                addrs, lowering=unsafe if getattr(unsafe, "replaces", False) else None
            ) if law_windows.has_law_windows(arch, metas) else []
        else:
            raise ValueError("unknown hazard surface family %r" % (family,))
        out.extend(spacings(family, raws, texts=texts, addrs=addrs, stalls=stalls, metas=metas,
                            fsig=fsig, rows=rows, touching=touching))
    return out

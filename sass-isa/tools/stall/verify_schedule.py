#!/usr/bin/env python3
"""Self-verification of an emitted stall schedule.

verify_kernel returns hazard records: dependency sites spaced below the
evidence floor of their pair, straight-line on each window's
shortest path, WAR against every earlier unscoreboarded reader, and
loop-carried across backward edges.  fill_stalls.py refuses a cubin with any.

``floors`` is a PairFloors chain (what repair_schedule schedules against) or
the legacy pooled dict, which fails open on a missing pair.  In chain mode a
RAW or WAW window saturated at the encoding cap passes only behind a producer whose
interlock holds the dependent row (stall_rows.SAT_INTERLOCKED), since the stalls cannot
widen it; every other saturated window refuses, WAR included.  Loop-carried checks
stay on the pooled floors, as repair does.

verify_kernel and the helpers stallwalk_native ports live here; the path edges,
loops, floors, guard and law windows, LDGSTS fill rule and contract guard each have
their own module (stall_paths, stall_loops, stall_floors, guard_law, law_windows,
ldgsts_fill, contract_guard).
"""

import bisect
import collections
import os
import threading
from functools import partial

from analyze_deps import kind_of as _kind, roles_cached, roles_rows_cached, war_reads, war_role, waw_role, metas_key
import query_reads
import silicon_rules
import floor_queries
import unsafe_rows as _unsafe_rows
from mine_floors_strict import guard_only_reg, guard_reg_of, low_reg
from silicon_rules import issue_floor_producers, issue_floors
from stall_rows import (
    _ALWAYS, BRANCHES, _canon_arch, guard_may_skip, _native_mode, SAT_INTERLOCKED,
    SAT_MMA_TRAIN, write_count, XU_ORDER_TRIES)
from stall_floors import (
    async_read_rows, _dep_floor, earlier_horizon, earlier_reader_rows, earlier_war_cap,
    earlier_war_floor, _raw_floor)
from stall_laws import raise_to, sb_law_pdest, sb_raw_law, sb_waw_law, war_kind
from stall_loops import loop_covered, loop_edges, loop_min_paths, loop_targets, loop_walk_bodies
from stall_paths import path_edges
from law_windows import read_setter_tokens, xu_order_rows
from ldgsts_fill import ldgsts_fill_records
from contract_guard import (
    contract_refresh, contract_violations, ContractRecord, ContractUnavailable, RowsRoute)


#: rows after which the walk cannot name the next executed word, so the next
#: issue pays every active floor.  (== predict_stall)
ISSUE_FLOOR_BREAKS = frozenset(BRANCHES | {
    "JMXU", "CALL", "RET", "EXIT", "KILL", "BPT", "BREAK", "BSYNC",
    "WARPSYNC", "ENDCOLLECTIVE", "NANOSLEEP"})

#: Opt-in per-edge ledger: a list receives one dict per straight-line
#: edge verify_kernel floor-checks in chain mode.  The verdict never depends on it.
EDGE_SINK = None


def _below_edge_floor(record):
    floor = record["fl"]
    return floor is not None and record["sp"] < floor


class FailingEdges(list):
    """A diagnostic ledger that only requests edges below their floor."""

    def append(self, record):
        if _below_edge_floor(record):
            super().append(record)


def _sink_edge(rec, chain, recompute):
    """Append ``rec`` to EDGE_SINK with the floor's tier.  PairFloors publishes
    the tier only under predict_stall.REASONS, so ``recompute`` asks again
    with it on."""
    if isinstance(EDGE_SINK, FailingEdges) and not _below_edge_floor(rec):
        return
    import predict_stall as _ps
    saved_src = getattr(chain, "_last_src", None)
    try:
        chain._last_src = None
        with _ps.call_policy({"REASONS": True}):
            again = recompute()
        rec["src"] = chain._last_src
        if again != rec["fl"]:
            rec["src_mismatch"] = again
    except Exception as e:          # noqa: BLE001 -- recorded, the verdict stands
        rec["src"] = None
        rec["src_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    finally:
        try:
            chain._last_src = saved_src
        except Exception:           # noqa: BLE001 -- a chain without the slot
            pass
    EDGE_SINK.append(rec)


def cover_tokens(arch, texts, metas):
    """Per-row cover tokens of the walks, from the barrier generator's: ``(cq, cqs, crq,
    crqs, crqr, crqg, nosb, cwr, cwo)``, the result and read queues, their setter forms
    (None on a guarded row, which never covers), B2's read-side exception, value-no-op
    barriers (floored whatever the word says) and the XU_RCOVER-scoped WAR
    result cover."""
    from sass_sched.barriers import cover_token, read_cover_token, sb_value_noop
    from verify_barriers import xu_war_result_rows
    cq = [cover_token(arch, m[3], t) for t, m in zip(texts, metas)]
    crq = [read_cover_token(m[3]) for m in metas]
    nosb = [sb_value_noop(arch, m[3]) for m in metas]
    guarded = [t.lstrip().startswith("@") for t in texts]
    cqs = [None if g else q for g, q in zip(guarded, cq)]
    crqs = [None if g else q for g, q in zip(guarded, crq)]
    crqr, crqg = read_setter_tokens(arch, texts, metas, crq)
    cwr, cwo = xu_war_result_rows(arch, texts, cq)
    return cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo


def _opaque_rows(n, lw, lr, pr, rd_rows, wr_rows, lww=None):
    """The rows an opaque source's windows can meet, in row order.  A module
    function so the positive control can drop rows."""
    hit = set()
    for r in lw:
        hit.update(rd_rows.get(r, ()))
    for d in (lw if lww is None else lww, lr, pr):
        for r in d:
            hit.update(wr_rows.get(r, ()))
    return sorted(hit)


def _opq_keep(d, keep):
    out = {}
    for r, es in d.items():
        k = tuple(e for e in es if keep(e))
        if k:
            out[r] = k
    return out


class _NoMemo(Exception):
    """An argument _MemoChain cannot key by value: the call is not kept."""


def _memo_key_arg(x):
    t = type(x)
    if t is str or t is int or t is bool or x is None:
        return x
    if t is tuple:
        return tuple(_memo_key_arg(y) for y in x)
    from analyze_deps import Units
    if t is Units and set(vars(x)) <= {"units"}:
        return (Units, str.__str__(x), _memo_key_arg(x.units))
    if t is _unsafe_rows.Pos:
        # what a RAW read's law clamp reads (its descriptions, or its rows) is part of its
        # floor
        return (t, tuple(_memo_key_arg(y) for y in x), x.texts, x.law)
    if t is _unsafe_rows.Row:
        return x.key()
    raise _NoMemo


#: where raw() and dep() take the arch: _MemoChain keeps each arch's answers apart
_ARCH_ARG = {"raw": 0, "dep": 1}


class _MemoChain:
    """A floor chain whose raw() and dep() answers verify_kernel keeps: for the
    share scope when one is open (_scope_floors, one dict per arch: an apply's walks
    ask the same floors again), else for one walk (its passes ask them again).
    While the floor queries are recorded (query_reads.recording, a junction answer's),
    every query, whenever the chain was taken, answers only from what it asked inside
    that same recording, so the recording notes each floor the answer consumed.
    ``scoped`` False keeps them in ``_memo``, this object's own, which the junction
    program fills and clears itself."""
    __slots__ = ("_chain", "_memo", "_scoped", "_mine", "_recording", "_recorded")

    def __init__(self, chain, scoped=True):
        self._chain = chain
        self._memo = {}
        self._scoped = {} if scoped else None   # arch -> the dict _scope_floors gives it
        # SASS_SCHED_SHARE_CHECK=1: each answer an earlier walk kept is asked again,
        # once per walk, so a key that misses an input fails loudly
        self._mine = set() if scoped and os.environ.get("SASS_SCHED_SHARE_CHECK") == "1" else None
        self._recording = self._recorded = None   # the recordings open, and what was asked in them

    def _ask(self, name, a, k):
        try:
            memo = self._memo
            if self._scoped is not None:
                recording = query_reads._ACTIVE.get()
                if recording:
                    if self._recording is not recording:
                        self._recording, self._recorded = recording, {}
                    memo = self._recorded
                else:
                    arch = a[_ARCH_ARG[name]]
                    memo = self._scoped.get(arch)
                    if memo is None:
                        memo = self._scoped[arch] = _scope_floors(self._chain, arch)
            key = (name, tuple(_memo_key_arg(x) for x in a),
                   tuple((n, _memo_key_arg(v)) for n, v in k.items()))
            v = memo.get(key, memo)
        except (_NoMemo, TypeError, IndexError):
            return getattr(self._chain, name)(*a, **k)
        if v is memo:
            v = getattr(self._chain, name)(*a, **k)
            if len(memo) >= 16384:
                memo.pop(next(iter(memo)), None)
            memo[key] = v
            if self._mine is not None:
                self._mine.add(key)
        elif self._mine is not None and key not in self._mine:
            self._mine.add(key)
            if getattr(self._chain, name)(*a, **k) != v:
                import barrier_flow
                raise barrier_flow.KeptAnswerDiffers(
                    "a kept %s floor differs from a fresh one: floor_key misses "
                    "something the chain reads" % name)
        return v

    def raw(self, *a, **k):
        return self._ask("raw", a, k)

    def dep(self, *a, **k):
        return self._ask("dep", a, k)

    def __getattr__(self, name):
        return getattr(self._chain, name)

    @staticmethod
    def fits(chain, unsafe):
        """Only a PairFloors with pure lookups: the ledger off, no EDGE_SINK, and no lowering but one that is
        a function of the floor arguments (unsafe_rows.keyed), on the chain class it installs."""
        import predict_stall as _ps
        return ((type(chain) is _ps.PairFloors if unsafe is None else _unsafe_rows.keyed(chain)) and EDGE_SINK is None
                and not _ps._call_state().REASONS and _ps.REPAIR_MEMO)


def floor_key(chain, arch):
    """What ``chain``'s floor answers on ``arch`` read beyond their arguments that can change
    inside a share scope (sass_sched.share_scope), as the key part of every answer kept there
    that asks them: the chain and its slots, its maps' revisions (floor_bounds.state), the
    silicon rules, and the timing law's inputs on ``arch``: the law and NVIDIA's contract with
    its switches (hardware_timing.inputs_id, which the law clamp's floors key on too), the WAW
    law's inputs (stall_laws._waw_law_inputs: the arch's pipe catalog, the identical-arch files
    and the own-forms table in force, as the WAW law's own memo keys) and what the law's
    descriptions read (resolve.describe_inputs). barrier_flow adds the environment, the
    dependency catalog, the predictor policy's flags and the classifier's tables. The code and
    the other module tables are fixed for the scope, as share_scope's contract has it.

    None keeps nothing: a map is not tracked, a part cannot be read, or a recording of the floor
    queries is open (query_reads.recording). A recorded answer (sass_sched.junction's) is checked
    later by asking its queries again, so an answer kept inside one would leave the recording
    short, and a floor written later would not reach it (as _junction_context's direct lookup,
    which refuses its memo there too)."""
    import barrier_flow
    import floor_bounds
    import hardware_timing
    import query_reads
    import stall_laws
    if query_reads._ACTIVE.get():
        return None
    try:
        state = floor_bounds.state(chain)
        if state is None:
            return None
        R = stall_laws._timing_resolve()
        roles = chain.war_role_state(arch) if getattr(chain, "war_role_falls", None) else ()
        # a lowering is in owner_key by identity; bind_floors changes its answers in place and bumps _gen
        return (query_reads.owner_key(chain), state, roles, barrier_flow._Snap((silicon_rules.data(),)),
                getattr(getattr(chain, "unsafe", None), "_gen", None),
                hardware_timing.inputs_id(R), stall_laws.WAW_LAW_ON, stall_laws._waw_law_inputs(R, arch),
                R.describe_inputs(arch))
    except Exception:  # noqa: BLE001 - an unreadable part keys nothing
        return None


def _scope_floors(chain, arch):
    """The floor answers of ``chain`` on ``arch`` kept for the share scope
    (sass_sched.share_scope), a dict every walk inside it fills, keyed by floor_key; a fresh
    dict, this walk's own, outside a scope or when floor_key keeps nothing."""
    import barrier_flow

    def key():
        floors = floor_key(chain, arch)
        return None if floors is None else ("verify_kernel.floors", arch) + floors
    return barrier_flow.scoped_memo(key)


def reenter_row(je, p, x):
    """The lowest row past row x that a path from row p (p < x) reaches
    without running row x; None when every such path runs x.  A cover whose
    setter or wait is row x holds only before this row.
    (== repair_schedule)"""
    hi, dark = _reach(je, p, x)
    return x + 1 if dark else hi


def _reach(je, p, x):
    jumps, opaque = je
    lo, hi = p, None
    grew = True
    while grew:
        grew = False
        for s, d in jumps:
            if lo <= s < x:                  # reached before x
                if d < lo:
                    lo, grew = d, True
                elif d > x and (hi is None or d < hi):
                    hi, grew = d, True
            elif hi is not None and s >= hi:     # reached past x
                if x < d < hi:
                    hi, grew = d, True
                elif d < lo:
                    lo, grew = d, True
    for o in opaque:
        if lo <= o < x or (hi is not None and o >= hi):
            return None, True
    return hi, False


def jump_rows(je):
    return sorted({s for s, _d in je[0]}.union(je[1]))


def reenter_from(je, jrows, p, x):
    """reenter_row, None at once when no jump leaves rows p..x-1."""
    j = bisect.bisect_left(jrows, p)
    if j == len(jrows) or jrows[j] >= x:
        return None
    return reenter_row(je, p, x)


class Reach:
    """reenter_from over one edge set, memoized on the first jump row at or
    past p and x's place among the edges' rows."""

    __slots__ = ("je", "jrows", "pts", "memo")

    def __init__(self, je):
        self.je = je
        self.jrows = jump_rows(je)
        self.pts = sorted(set(self.jrows).union(d for _s, d in je[0]))
        self.memo = {}

    def __call__(self, p, x):
        jr = self.jrows
        j = bisect.bisect_left(jr, p)
        if j == len(jr) or jr[j] >= x:
            return None
        pts = self.pts
        xi = bisect.bisect_left(pts, x)
        key = (jr[j], xi, xi < len(pts) and pts[xi] == x)
        got = self.memo.get(key)
        if got is None:
            got = self.memo[key] = _reach(self.je, jr[j], x)
        return x + 1 if got[1] else got[0]


_REACH = collections.OrderedDict()


def reach_for(je):
    key = (tuple(je[0]), tuple(je[1]))
    got = _REACH.get(key)
    if got is None:
        got = _REACH[key] = Reach(je)
        if len(_REACH) > 16:
            _REACH.popitem(last=False)
    else:
        _REACH.move_to_end(key)
    return got


#: passes over the backward edges before the walks refuse
PATH_PASSES = 8
PATH_PASSES_MAX = 64


def path_passes(pe):
    """Passes the walks may take over ``pe``'s backward edges: each pass
    carries a window one backward edge further."""
    nb = sum(len(v) for v in pe.back.values())
    return min(PATH_PASSES_MAX, max(PATH_PASSES, nb + 2))


def join_windows(cur, add, sh, hop, P, C, back=False):
    """Join windows ``add`` arriving by edge ``hop`` (issue times ``sh``
    cycles behind) into ``cur``: per producer the later issue time, the
    smaller cover and the shorter path's route.  A backward edge drops the
    arriving covers: the walks carry only some backward edges, so a path
    around a loop that skips the wait never joins, and keeping the cover
    passed an uncovered read 4 cycles after a MUFU.  (verify_kernel,
    repair_schedule)"""
    if not add:
        return cur
    out = list(cur) if cur else []
    # A guarded rewrite can keep a producer twice; the first entry is the
    # arriving producer's.  Long lists get an index.
    first = None
    fast = C == 3 and P == 4
    C1 = C + 1
    for e in add:
        vt = e[0] + sh
        cv = 0 if back else e[C]
        p = e[P]
        if first is None and len(out) > 8:
            first = {}
            for k, c in enumerate(out):
                first.setdefault(c[P], k)
        if first is None:
            k = None
            for j, c in enumerate(out):
                if c[P] == p:
                    k = j
                    break
        else:
            k = first.get(p)
        if k is not None:
            c = out[k]
            cc = c[C]
            if vt >= c[0]:      # the later issue time: the arriving route
                if fast and len(c) == 6:
                    out[k] = (vt, c[1], c[2], cv if cv < cc else cc, c[4],
                              (e[5], hop))
                else:
                    out[k] = ((vt,) + c[1:C] + (cv if cv < cc else cc,)
                              + c[C1:-1] + ((e[-1], hop),))
            elif cv < cc:
                out[k] = c[:C] + (cv,) + c[C1:]
        else:
            if first is not None:
                first[p] = len(out)
            if fast and len(e) == 6:
                out.append((vt, e[1], e[2], cv, e[4], (e[5], hop)))
            else:
                out.append((vt,) + e[1:C] + (cv,) + e[C1:-1] + ((e[-1], hop),))
    return tuple(out)


def horizon_limit(t, hz):
    """The horizon's time line at clock ``t``: a window is inside while its
    issue time is above it.  None: every window is inside."""
    return None if hz is None else t - hz


def readers_inside(prior_r, r, t, hz):
    es = prior_r.get(r, ())
    if hz is None:
        return es
    lim = horizon_limit(t, hz)
    keep = tuple(e for e in es if e[0] > lim)
    if len(keep) != len(es):
        if keep:
            prior_r[r] = keep
        else:
            del prior_r[r]
    return keep


def prune_prior(prior_r, t, hz):
    """Drop the earlier readers past the horizon, so a register no row
    touches again keeps none (a cost bound)."""
    if hz is not None:
        for r in list(prior_r):
            readers_inside(prior_r, r, t, hz)


def queue_read(r, i, last_r, prior_r, sup, P, C, B, t=0, hz=None,
               bind=None, grd=None):
    """Row i reads r: the readers it replaces become earlier readers,
    except ones an unguarded write dropped on every path, row i's own,
    scoreboarded ones, ones past the horizon and ones that bind nothing.
    ``prior_r`` keeps one window per producer (the later time, the smaller
    cover), so the passes settle."""
    s = sup.get(r)
    if s is not None and i in s:
        s = s - {i}
        if s:
            sup[r] = s
        else:
            del sup[r]
        s = sup.get(r)
    lim = horizon_limit(t, hz)
    out = [e for e in prior_r.get(r, ())
           if e[P] != i and (lim is None or e[0] > lim)]
    for old in last_r.get(r, ()):
        if old[B] != 7 or old[P] == i or (s is not None and old[P] in s) \
                or (lim is not None and old[0] <= lim) \
                or (bind is not None and not bind[old[P]]) \
                or (grd is not None and grd[old[P]] == r):
            continue
        for k, e in enumerate(out):
            if e[P] == old[P]:
                hi = e if e[0] >= old[0] else old
                out[k] = ((hi[0],) + hi[1:C] + (min(e[C], old[C]),)
                          + hi[C + 1:])
                break
        else:
            out.append(old)
    if out:
        prior_r[r] = tuple(out)
    else:
        prior_r.pop(r, None)


def write_windows(cur, new, guarded, P):
    """A register's open windows after a write of it.  An unguarded write ends
    every earlier writer's window; a guarded one may not run, so they stay
    (`HMMA R4 ; @P0 LDG R4`, then a reader waiting the LDG's barrier
    read the HMMA's R4 24 cycles on, against 28)."""
    if not guarded or not cur:
        return (new,)
    return tuple(e for e in cur if e[P] != new[P]) + (new,)


#: roots that read another lane's register or a lane the guard does not pick:
#: the same-guard rule never hides a window from them
CROSS_LANE_READERS = frozenset(("SHFL", "R2UR", "REDUX", "MATCH", "VOTE",
                                "VOTEU"))


class GuardMasks:
    """The same-guard rules: the guard that lets a row run also ran an
    earlier write under the same guard, so the windows that write kept are
    dead to it.  Holds only while the predicate is not rewritten and the walk
    runs straight.  ``write`` also drops kept windows no floor can bind, so
    runs of guarded writes stay bounded (800 `@P0 MOV R4` went quadratic)."""

    def __init__(self, texts, metas, P, land=()):
        from verify_barriers import guard_may_skip, guard_never_runs, guard_of
        self.P = P
        self.land = frozenset(land)
        self.g, self.never = [], []
        for t in texts:
            g = (guard_of(t or "") or "").replace(" ", "")
            nv = bool(g) and guard_never_runs(g)
            self.never.append(nv)
            ok = guard_may_skip(g) and not nv
            self.g.append((g, g.lstrip("@!")) if ok else None)
        self.xl = [m[3] in CROSS_LANE_READERS
                   or (any(_kind(r) in ("UR", "UP") for r in m[1])
                       and any(_kind(r) in ("R", "P") for r in m[0]))
                   for m in metas]
        self.pw = [tuple(r for r in m[1] if _kind(r) in ("P", "UP"))
                   for m in metas]
        self.brk = [m[3] in ISSUE_FLOOR_BREAKS for m in metas]
        self.reset()

    def reset(self):
        self.pgen = {}
        self.born = {}
        self.masks = {}     # reg -> {(guard, pred, pgen): window identities}
        self.bypred = {}    # pred -> regs with a mask on it

    def cut(self):
        self.born.clear()
        self.masks.clear()
        self.bypred.clear()

    def enter(self, i):
        if i in self.land:
            self.cut()

    def _rule(self, i, r):
        """Row i's (guard, predicate) for register r, else None.  A uniform
        register takes a uniform guard only."""
        gi = self.g[i]
        if gi is None or (_kind(r) in ("UR", "UP")
                          and _kind(gi[1]) != "UP"):
            return None
        return gi

    def dead(self, i, r):
        gi = self._rule(i, r)
        ms = self.masks.get(r) if (gi is not None and not self.xl[i]) else None
        if not ms:
            return ()
        out = set()
        for (g, p, pg), ids in ms.items():
            if g == gi[0] and self.pgen.get(p, 0) == pg:
                out.update(ids)
        return out

    def write(self, i, r, cur, new, skip, alive=None):
        P = self.P
        if self.never[i]:
            return tuple(cur or ())
        out = write_windows(cur, new, skip, P)
        if not skip:
            self.masks.pop(r, None)
            return out
        keep = out[:-1]
        if alive is not None:
            keep = [e for e in keep if alive(e, r)]
        gi = self._rule(i, r)
        if gi is None:
            return tuple(keep) + (new,)
        g, p = gi
        pg = self.pgen.get(p, 0)
        keep = [e for e in keep if self.born.get((e[P], e[0])) != (g, pg)]
        ms = self.masks.get(r)
        if ms:
            live = {(e[P], e[0]) for e in keep}
            for k in list(ms):
                ms[k] &= live
                if not ms[k]:
                    del ms[k]
        if keep:
            self.masks.setdefault(r, {}).setdefault((g, p, pg), set()).update(
                (e[P], e[0]) for e in keep)
            self.bypred.setdefault(p, set()).add(r)
        self.born[(new[P], new[0])] = (g, pg)
        return tuple(keep) + (new,)

    def preds(self, i):
        """Row i's predicate writes void every rule on those predicates."""
        if self.never[i]:
            return
        for p in self.pw[i]:
            self.pgen[p] = self.pgen.get(p, 0) + 1
            for r in self.bypred.pop(p, ()):
                ms = self.masks.get(r)
                if ms:
                    for k in [k for k in ms if k[1] == p]:
                        del ms[k]


def floor_bound(metas, floor_of, ckey, pkey):
    """A memoized ``bound(p, r)``: the largest RAW / WAW floor any consumer of
    r can take from producer row p.  A window past it binds nothing more."""
    from stall_rows import UNPRUNED_WINDOWS
    if UNPRUNED_WINDOWS.get():
        # The bound only discards windows that cannot bind another row.
        # Keeping them asks the actual dependency floor at each read instead
        # of enumerating every possible consumer to prove a pruning bound.
        return lambda p, r: _ALWAYS
    rd, wr = {}, {}
    for c, m in enumerate(metas):
        for cls, tab, regs in (("raw", rd, m[0]), ("waw", wr, m[1])):
            for r in regs:
                tab.setdefault(r, {}).setdefault(ckey(cls, r, c), c)
    memo = {}

    def bound(p, r):
        k = (pkey(p, r), r)
        got = memo.get(k)
        if got is None:
            got = 0
            for cls, tab in (("raw", rd), ("waw", wr)):
                for c in tab.get(r, {}).values():
                    for clean in (True, False):
                        fl = floor_of(cls, p, r, c, clean)
                        if fl is not None and fl > got:
                            got = fl
            memo[k] = got
        return got
    return bound


def window_crosses(row, producer, route, consumer):
    """Whether this recorded window charges the focused row; None keeps the whole walk."""
    if row is None:
        return True
    if route is None:
        return producer <= row < consumer
    from contract_guard import route_rows
    return row in route_rows(producer, route, consumer)


def snapshot_windows(t, last_w, last_r, prior_r, sup, last_set, last_set_t,
                     hz=None):
    """The walks' windows at a row's exit.  Earlier readers past the horizon
    stay behind: carrying them made back-edge state alternate between passes."""
    if hz is None:
        pr = dict(prior_r)
    else:
        lim, pr = horizon_limit(t, hz), {}
        for r, es in prior_r.items():
            keep = tuple(e for e in es if e[0] > lim)
            if keep:
                pr[r] = keep
    return (t, dict(last_w), dict(last_r), pr, dict(sup),
            tuple(last_set), tuple(last_set_t))


def edge_snapshot(snap, s, reads, P):
    """The windows every edge from row s carries: all but s's own WAR reads,
    made before the edge was taken; the fall-through keeps them."""
    t0, lw, lr, pr, sp, ls, lst = snap
    out = None
    for r in reads:
        es = lr.get(r)
        if es and any(e[P] == s for e in es):
            if out is None:
                out = dict(lr)
            es = tuple(e for e in es if e[P] != s)
            if es:
                out[r] = es
            else:
                del out[r]
    if out is None:
        return snap
    return (t0, lw, out, pr, sp, ls, lst)


def edge_windows(snap, flt, P, cache):
    """The windows of ``snap`` an edge carries under its path_edges filter
    ``flt`` (None: all)."""
    if flt is None:
        return snap
    k = id(flt)
    if k in cache:
        return cache[k]
    t0, lw, lr, pr, sp, ls, lst = snap
    tag, keep = flt
    if tag == "outer":
        # a loop the loop walk takes sees only earlier readers from
        # outside its body
        pr = {r: es2 for r, es2 in
              ((r, tuple(e for e in es if e[P] not in keep))
               for r, es in pr.items()) if es2}
        got = cache[k] = ((t0, {}, {}, pr, sp, ls, lst) if pr else None)
        return got
    if tag == "regs":
        lw, lr, pr, sp = ({r: v for r, v in d.items() if r in keep} for d in (lw, lr, pr, sp))
    else:
        def _rows(d):
            out = {}
            for r, es in d.items():
                es = tuple(e for e in es if e[P] in keep)
                if es:
                    out[r] = es
            return out
        lw, lr, pr = _rows(lw), _rows(lr), _rows(pr)
    got = cache[k] = (t0, lw, lr, pr, sp, ls, lst)
    return got


def join_state(t, snap, hop, back, last_w, last_r, prior_r, sup, last_set,
               last_set_t, P, C, hz=None):
    """Join ``snap`` arriving by ``hop`` into the walk's windows, in place.  A
    reader a write dropped stays dropped only on both sides; a scoreboard's
    set time survives only where both sides name the same setter."""
    t0, lw, lr, pr, sp, ls, lst = snap
    sh = t - t0
    for dst, src in ((last_w, lw), (last_r, lr)):
        get = dst.get
        for r, es in src.items():
            if not es:
                # A never-run write leaves an empty list; joining it where r is
                # closed stored None, which the next read of r raised on.
                continue
            cur = get(r)
            if cur is es and sh >= 0 and not back:
                dst[r] = tuple((e[0] + sh, e[1], e[2], e[3], e[4], (e[5], hop))
                               if len(e) == 6 else
                               (e[0] + sh,) + e[1:-1] + ((e[-1], hop),)
                               for e in es)
            else:
                dst[r] = join_windows(cur, es, sh, hop, P, C, back)
    for r, es in pr.items():
        j = join_windows(prior_r.get(r, ()), es, sh, hop, P, C, back)
        if hz is not None:
            lim = horizon_limit(t, hz)
            j = tuple(e for e in j if e[0] > lim)
        if j:
            prior_r[r] = j
        else:
            prior_r.pop(r, None)
    for r in list(sup):
        v = sup[r] & sp.get(r, frozenset())
        if v:
            sup[r] = v
        else:
            del sup[r]
    for b in range(6):
        if ls[b] == last_set[b] and lst[b] + sh > last_set_t[b]:
            last_set_t[b] = lst[b] + sh


def wait_keys(mask, t, last_set, last_set_t, last_set_q, last_set_rq):
    """What a wait on ``mask`` at clock ``t`` can cover: the queue tokens of
    the waited setters it sees (set 2+ cycles before) and their rows."""
    qw, qr, ps = set(), set(), set()
    while mask:
        b = (mask & -mask).bit_length() - 1
        mask &= mask - 1
        if last_set[b] >= 0:
            ps.add(last_set[b])
        if t - last_set_t[b] >= 2:
            if last_set_q[b] is not None:
                qw.add(last_set_q[b])
            if last_set_rq[b] is not None:
                qr.add(last_set_rq[b])
    return qw, qr, ps


def drop_readers(i, writes, prior_r, last_r, sup, reenter, P):
    """An unguarded write at row i drops an earlier reader only where every path
    from the reader runs the write; the latest readers dropped on every path go to
    ``sup``.  (verify_kernel, repair_schedule)"""
    for r in writes:
        pr = prior_r.get(r)
        if pr:
            keep = tuple(e for e in pr if reenter(e[P], i) is not None)
            if keep:
                prior_r[r] = keep
            else:
                del prior_r[r]
        dropped = frozenset(e[P] for e in last_r.get(r, ()) if reenter(e[P], i) is None)
        if dropped:
            sup[r] = dropped


def reach_rules(reach_of):
    """The write-drop path tests over ``reach_of`` (reach_for's Reach), memoized for one walk:
    ``reenter(p, x)``, ``runs(p, x, c)`` (every path from p runs x before row c) and
    ``until(p, x)`` (the row a cover set at x holds before).  (verify_kernel,
    repair_schedule)"""
    memo = {}

    def reenter(p, x):
        k = (p, x)
        if k not in memo:
            memo[k] = reach_of(p, x)
        return memo[k]

    def runs(p, x, c):
        e = reenter(p, x)
        return e is None or e > c

    def until(p, x):
        e = reenter(p, x)
        return _ALWAYS if e is None else e
    return reenter, runs, until


def cover_rules(sets, runs, ctrls, crq, crqg, cwr, cwo):
    """The walks' cover tests at clock t, row i: ``covered(mask, p, q, t, i)`` for a
    result window and ``war_cover(mask, p, sp, t, i)`` for a reader's.  ``sets``:
    wait_keys' four scoreboard lists.  (verify_kernel, repair_schedule)"""
    last_set, last_set_t, last_set_q, last_set_rq = sets

    def covered(mask, p, q, t, i, tab=last_set_q, ok=None):



        if q is None:
            return False
        while mask:
            b = (mask & -mask).bit_length() - 1
            x = last_set[b]
            if x > p and tab[b] == q and t - last_set_t[b] >= 2 \
                    and (ok is None or ok[x]) and runs(p, x, i):
                return True
            mask &= mask - 1
        return False

    def war_cover(mask, p, sp, t, i):




        b = ctrls[p][2]
        return (covered(mask, p, crq[p], t, i, last_set_rq)
                or (crqg[p] is not None and covered(mask, p, crqg[p], t, i, last_set_rq))
                or (b != 7 and sp >= 2 and last_set[b] == p and bool((mask >> b) & 1))
                or covered(mask, p, cwr[p], t, i, ok=cwo))
    return covered, war_cover


def extend_covers(i, mask, t, last_w, last_r, prior_r, sets, tok, covered, war_covered,
                  until, P, C):
    """A wait on ``mask`` at row i covers a window up to the first row a path from
    its producer reaches without the wait.  ``sets``: wait_keys' four scoreboard lists;
    ``tok``: (cq, crq, crqg).  (verify_kernel, repair_schedule)"""
    cq, crq, crqg = tok
    qw, qr, ps = wait_keys(mask, t, *sets)
    for dct, war in ((last_w if qw else {}, False), (last_r, True), (prior_r, True)):
        for r, es in list(dct.items()):
            new = None
            for k, e in enumerate(es or () if war else es):
                p = e[P]
                if e[C] == _ALWAYS:
                    continue
                if war:
                    if not (cq[p] in qw or crq[p] in qr or crqg[p] in qr or p in ps) \
                            or not war_covered(mask, p, t - e[0], t, i):
                        continue
                elif cq[p] not in qw or not covered(mask, p, cq[p], t, i):
                    continue
                u = until(p, i)
                if u > e[C]:
                    new = new or list(es)
                    new[k] = e[:C] + (u,) + e[C + 1:]
            if new:
                dct[r] = tuple(new)


def set_barriers(i, t, wb, rb, sets, q, rq, rqr):
    """Row i at clock t sets write barrier ``wb`` and read barrier ``rb`` (7: none), with
    its result cover token ``q`` and read-queue tokens ``rq`` / ``rqr``."""
    last_set, last_set_t, last_set_q, last_set_rq = sets
    if wb != 7:
        last_set[wb], last_set_t[wb], last_set_q[wb], last_set_rq[wb] = i, t, q, rq
    if rb != 7:
        last_set[rb], last_set_t[rb], last_set_rq[rb] = i, t, rqr
        if rb != wb:
            last_set_q[rb] = None   # a read barrier: no result cover


def _canon_back(back, cache=None, regs=None):
    """The windows the backward edges carry, by elapsed time, keyed by the
    edges carrying each snapshot: the passes' fixed-point test.  ``regs``
    limits it to those registers (repair's register-only passes)."""
    out, keep = {}, {}
    for k, (snap, hops) in _snap_groups(back).items():
        # a register-limited pass neither reads nor keeps the cache
        hit = cache.get(k) if cache is not None and regs is None else None
        if hit is None or hit[0] is not snap:
            hit = (snap, _canon_snap(snap, regs))
        if regs is None:
            keep[k] = hit
        out[tuple(sorted(hops))] = hit[1]
    if cache is not None:
        cache.clear()
        cache.update(keep)
    return out


def _snap_groups(back):
    """{id(snapshot): (snapshot, the edges carrying it)}"""
    groups = {}
    for snaps in back.values():
        for snap, hop in snaps:
            groups.setdefault(id(snap), (snap, []))[1].append(hop)
    return groups


def _back_groups(back):
    return {tuple(sorted(hops)): snap for snap, hops in _snap_groups(back).values()}


def _back_equal(a, b):
    """``_canon_back(a) == _canon_back(b)`` without building either
    (the test fails on every pass but the last)."""
    ga, gb = _back_groups(a), _back_groups(b)
    if ga.keys() != gb.keys():
        return False
    for k, sa in ga.items():
        sb = gb[k]
        if sa is sb:
            continue
        ta, tb = sa[0], sb[0]
        if sa[5] != sb[5] or any(ta - x != tb - y for x, y in zip(sa[6], sb[6])):
            return False
        if sa[4].keys() != sb[4].keys() or any(
                set(v) != set(sb[4][r]) for r, v in sa[4].items()):
            return False
        for da, db in ((sa[1], sb[1]), (sa[2], sb[2]), (sa[3], sb[3])):
            if da.keys() != db.keys():
                return False
            for r, ea in da.items():
                eb = db[r]
                if ea is eb and ta == tb:
                    continue
                if len(ea) != len(eb) or sorted(
                        (ta - e[0],) + e[1:-1] for e in ea) != sorted(
                        (tb - e[0],) + e[1:-1] for e in eb):
                    return False
    return True


def _canon_snap(snap, regs=None):
    t0, lw, lr, pr, sp, ls, lst = snap
    if regs is not None:
        lw, lr, pr, sp = ({r: d[r] for r in regs if r in d}
                          for d in (lw, lr, pr, sp))
    wins = tuple(tuple(sorted((r, tuple(sorted((t0 - e[0],) + e[1:-1] for e in es)))
                              for r, es in d.items())) for d in (lw, lr, pr))
    return wins + (tuple(sorted((r, tuple(sorted(v))) for r, v in sp.items())), ls,
                   tuple(t0 - x for x in lst))


def _sat_spacing(ctrls, p, c):
    """Maximum encodable spacing for [p, c): every slot at the cap of 15.  Not
    yield-aware: yields are the scheduler's own output, so a window saturated
    only by one can be widened by clearing it."""
    return 15 * (c - p)


def _sat_refuses(arch, pfs, cfs, ctext, r):
    """A saturated RAW window refuses unless producer ``pfs``'s interlock holds
    the reader on ``arch`` (SAT_INTERLOCKED)."""
    return pfs.split(".", 1)[0] not in SAT_INTERLOCKED.get(_canon_arch(arch), ())


def _sat_waw_refuses(arch, pfs, cfs):
    """A saturated WAW window refuses unless the earlier writer's interlock holds
    the later one (SAT_INTERLOCKED), or both are warp-MMAs whose measured landing
    times put the later write last (SAT_MMA_TRAIN) and the producer's WAW law
    names no MMA overwriter.  Otherwise the earlier writer's late write
    may land on top of the later one."""
    a = _canon_arch(arch)
    held = SAT_INTERLOCKED.get(a, ())
    if pfs.split(".", 1)[0] in held:
        return False
    if cfs.split(".", 1)[0] in held:
        return True     # an interlocked writer is no train member (the native walk's packed answer)
    train = SAT_MMA_TRAIN.get(a, ())
    if pfs.split(".", 1)[0] not in train or cfs.split(".", 1)[0] not in train:
        return True
    e = silicon_rules.waw_evidence(arch, pfs, cfs, "R")
    return bool(e and e.get("mma_overwriters"))


def xu_ordered(readers, orderers, runs, p, c):
    """The WAR from reader p to overwriter c is ordered by XU issue order: an
    orderer of p's form runs on every path between them.  The warp
    issues past it only once the XU accepted it, after p read its sources."""
    if readers is None or readers[p] is None:
        return False
    k = bisect.bisect_left(orderers, c, key=lambda o: o[0]) - 1
    for _ in range(XU_ORDER_TRIES):
        if k < 0 or orderers[k][0] <= p:
            return False
        x, forms = orderers[k]
        if readers[p] in forms and runs(p, x, c):
            return True
        k -= 1
    return False


TIMING_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "timing")


_TIMING_LOCK = threading.RLock()


def timing_module(name):
    """sass-isa/timing/<name>.py as ``sass_isa_timing_<name>`` (never a bare
    name a cwd module could shadow), loaded once under a lock."""
    import importlib.util
    import sys
    key = "sass_isa_timing_" + name
    mod = sys.modules.get(key)
    if mod is not None:
        return mod
    with _TIMING_LOCK:
        mod = sys.modules.get(key)
        if mod is not None:
            return mod
        path = os.path.join(TIMING_DIR, name + ".py")
        if not os.path.isfile(path):
            raise ContractUnavailable(
                "the contract guard needs %s (ship sass-isa/timing/%s.py beside "
                "tools/stall)" % (path, name))
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
        return mod


def positions_path():
    return os.path.join(TIMING_DIR, "contract_positions.json")


def verify_kernel(arch, metas, addrs, stalls, ctrls, full_sig, floors,
                  texts, with_prod=False, with_route=False, ldgsts_fill=True,
                  contract_guard=False):
    """The hazard records of an emitted schedule.

    metas[i] = (reads, writes, sig, root, barrier); ctrls[i] = (stall, yld,
    wrtdb, readb, watdb, reuse); ``floors`` a PairFloors chain or the legacy
    pooled dict.  ``with_prod`` appends the producer row, ``with_route`` also
    the window's route.  ``contract_guard`` adds a ``raw`` record for
    every read spaced below NVIDIA's STRONG contract (ContractUnavailable
    when its timing file is missing).  The LDGSTS fill rule's records come
    last unless ``ldgsts_fill=False``."""
    from stall_rows import FOCUS_ROW, FOCUS_CHECK_SPACING
    if FOCUS_ROW.get() is not None:
        from _junction_program import verify
        prepared = verify(arch, metas, addrs, stalls, ctrls, full_sig, floors, texts,
                          with_prod, with_route, ldgsts_fill, contract_guard)
        if prepared is not None:
            return prepared
    n = len(metas)
    focus = FOCUS_ROW.get()
    check_spacing = FOCUS_CHECK_SPACING.get()
    prefix = [0]
    for stall in stalls:
        prefix.append(prefix[-1] + stall)
    def needs_window(producer, route, consumer, spacing):
        if window_crosses(focus, producer, route, consumer):
            return True
        if not check_spacing:
            return False
        from contract_guard import route_rows
        path_spacing = (prefix[consumer] - prefix[producer] if route is None and producer <= consumer
                        else sum(stalls[k] for k in route_rows(producer, route, consumer)))
        return spacing != path_spacing
    haz = []
    if contract_guard:
        contract_refresh()
    contracts = (contract_violations(arch, texts, metas, full_sig, ctrls, addrs)
                 if contract_guard and focus is not None else None)
    needed_rawfl = ({(p, addrs[c], r) for p, c, r, _d, _ct, _rows, span in contracts
                     if (p <= focus < c if span is None else focus in span)}
                    if contracts is not None else set())
    marker_consumers = {addr for _p, addr, _r in needed_rawfl}
    from stall_rows import SOURCE_WINDOW
    source_window = SOURCE_WINDOW.get()
    def outside_window(p, c):
        return source_window is not None and (p not in source_window.rows or c not in source_window.rows)
    from stall_rows import PROBE_COVERAGE
    if PROBE_COVERAGE.get():



        ctrls = [list(c) for c in ctrls]
        for i in range(1, n):
            if stalls[i - 1] >= 2:
                for b in ctrls[i - 1][2:4]:
                    if b != 7:
                        ctrls[i][4] &= ~(1 << b)
    _rawfl = {}     # (writer row, reader addr, register) -> largest raw floor

    def _put_to(h, rawfl, rec, prod, route=None, cls=tuple):
        if rec[0] in ("raw", "raw-loop") and prod is not None:
            k = (prod, rec[1], rec[4])
            if rec[6] is not None and rec[6] > rawfl.get(k, -1):
                rawfl[k] = rec[6]
        h.append(cls(rec + ((prod, route) if with_route else (prod,) if with_prod else ())))

    def _put(rec, prod, route=None, cls=tuple):
        _put_to(haz, _rawfl, rec, prod, route, cls)
    chain = None if isinstance(floors, dict) else floors
    import barrier_flow
    def row_facts():
        gds = gonly = low_w = cq = cqs = crq = crqs = crqr = crqg = nosb = cwr = cwo = None
        xrd, xor_ = None, []
        skips = [guard_may_skip(t) for t in texts]
        e_late, e_bind, e_grd = earlier_reader_rows(arch, metas, texts)
        e_cap = earlier_war_cap()
        hz = earlier_horizon(arch, e_cap)
        if chain is not None:
            gds = [guard_reg_of(t) for t in texts]
            gonly = [guard_only_reg(t) for t in texts]
            low_w = [low_reg(m[1]) for m in metas]
            cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo = cover_tokens(arch, texts, metas)
            xrd, xor_ = xu_order_rows(arch, texts)
        from sass_sched.barriers import raw_law_producer, waw_law_producer
        rawnb = [raw_law_producer(arch, m[3]) for m in metas]
        wawnb = [waw_law_producer(arch, m[3]) for m in metas]
        roles = roles_rows_cached(texts, reader=roles_cached)
        return (gds, gonly, low_w, cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo,
                xrd, xor_, skips, e_late, e_bind, e_grd, e_cap, hz, rawnb, wawnb, roles)
    def facts_key():
        return ('verify_rows', arch, tuple(texts), chain is not None,
                metas_key(metas),
                barrier_flow._Snap((silicon_rules.data(),)))
    (gds, gonly, low_w, cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo,
     xrd, xor_, skips, e_late, e_bind, e_grd, e_cap, hz, rawnb, wawnb, roles) = \
        barrier_flow.kept(facts_key, row_facts, lambda value: value)





    def _sb_ca(r, c):
        kd_ = _kind(r)
        if kd_ not in ("P", "UP"):
            kr_ = kd_
        elif r == (guard_reg_of(texts[c]) if gds is None else gds[c]):
            go = guard_only_reg(texts[c]) if gonly is None else gonly[c]
            kr_ = kd_ + (".G" if r == go else ".GD")
        else:
            kr_ = kd_ + ".D"
        return (full_sig[c], kr_)

    def _sb_pa(p, r):
        return (full_sig[p], sb_law_pdest(texts[p], r))

    def _sb_from(pa, ca):
        if ca[1].endswith(".GD"):
            kd_ = ca[1][:-3]
            return raise_to(sb_raw_law(arch, pa[0], ca[0], kd_ + ".G", pa[1]),
                            sb_raw_law(arch, pa[0], ca[0], kd_ + ".D", pa[1]))
        return sb_raw_law(arch, pa[0], ca[0], ca[1], pa[1])

    def _sb_law(p, c, r):
        return _sb_from(_sb_pa(p, r), _sb_ca(r, c))

    def _sbw_pa(p):
        return (full_sig[p],)

    def _sbw_from(pa, kd, ca):
        return sb_waw_law(arch, pa[0], ca[1], kd)

    def _sbw_law(p, c, r):
        return _sbw_from(_sbw_pa(p), _kind(r), _dep_ca("waw", r, c))

    def _half(lw, r):
        lo = None if low_w is None else low_w[lw[5]]
        return 0 if (lo is None or r == lo) else 1

    # the registers each row reads asynchronously: an overwriter's WAR takes at least the
    # reader's own write order (async_read_rows)
    asy = async_read_rows(texts, roles)
    war_roles = chain.war_read_roles(arch, full_sig, roles) if getattr(chain, "war_role_falls", None) else {}
    position_aware = chain is not None and getattr(chain, "position_aware", False)
    waw_regs = chain is not None and getattr(chain, "waw_regs", False)
    # unsafe_measured lowers at lookup; floor_bound reads the unlowered base
    unsafe = getattr(chain, "unsafe", None)
    base = getattr(chain, "inner", chain)
    if chain is not None and _MemoChain.fits(chain, unsafe):
        chain = _MemoChain(chain)
        base = chain if base is chain._chain else \
            _MemoChain(base) if _MemoChain.fits(base, None) else base
    # the timing law the clamp answers each RAW read from, by the read's descriptions of its two
    # rows: one law object for the whole call
    _lawf = None
    if position_aware:
        import predict_stall as _ps0
        if _ps0._call_state().LAW_CLAMP:
            import hardware_timing
            _lawf = hardware_timing.law_floors(arch)

    descriptions = {}
    def _ldesc(c, r, side):
        if _lawf is None:
            return None
        key = (c, r, side)
        if key not in descriptions:
            descriptions[key] = _lawf.describe(texts[c], r, side)
        return descriptions[key]

    def _rpos(p, c, r):
        if unsafe is not None:
            return _unsafe_rows.raw_pos(roles[p], roles[c], r, texts[p], texts[c])
        return (roles[p][0].get(r, "d-1h0"), roles[c][1].get(r, "?-1h0"))

    def dpos(p, r, c):
        return {} if unsafe is None else \
            {"pos": _unsafe_rows.dep_pos(roles[p], roles[c], r, texts[p], texts[c])}

    # The ledger also records roles for which no signed row exists.
    dep_role = chain is not None and getattr(chain, "dep_role", False)

    def _drole(cls, p, r, c):
        return (waw_role(roles[p], roles[c], r) if cls == "waw"
                else war_role(roles[p], r))

    def drole(cls, p, r, c):
        return {"role": _drole(cls, p, r, c)} if dep_role else {}

    def _role_rec(cls, p, pfs, r, c, ch):
        role = _drole(cls, p, r, c)
        rf = getattr(ch, "role_floor", None)
        row = rf(cls, arch, pfs, role, full_sig[c]) if rf else None
        return {"role": role, "role_fl": None if row is None else row[0]}

    # Straight-line: every window is timed by its shortest path.  At
    # each forward edge the source's windows join the target's, so a write,
    # read or cover on skipped rows holds on their path only.  A CALL clears
    # nothing.  Backward edges take passes to a fixed point; an opaque
    # edge's windows are checked against every row.  (== repair_schedule)
    t = 0
    # reg -> open windows, one per producer: (time, sig, fsig, barrier,
    # cover, producer, route)
    last_w = {}
    last_r = {}
    # reg -> earlier unscoreboarded readers reaching this row.  Each is
    # checked on its own: a later reader stands in for none, and an
    # unguarded write drops one only where every path runs the write.
    prior_r = {}
    _sup = {}
    last_set = [-1] * 6   # scoreboard b -> most recent SET row (launch: idle)
    last_set_q = [None] * 6  # ...its cover token (None: read barrier,
    #                          guarded, or no in-order cover)
    last_set_rq = [None] * 6  # ...its read-queue token (WAR cover)
    last_set_t = [0] * 6  # ...and that setter's issue time
    sets = (last_set, last_set_t, last_set_q, last_set_rq)     # wait_keys' order

    def _war_covered(mask, e, c, sp):
        # an overwriter in the reader's own in-order result queue writes after
        # the reader collected (NVIDIA: I2F.S16 over I2F.S16 1 cycle later)
        return c < e[4] or _war_cover(mask, e[5], sp, t, i) or (
            cq[e[5]] is not None and cq[c] == cq[e[5]])

    def _war_prior(r, c, sk, mask):
        # each earlier reader holds on its own; past the horizon it is
        # dropped unchecked
        for e in readers_inside(prior_r, r, t, hz):
            if outside_window(e[5], c):
                continue
            if not needs_window(e[5], e[6], c, t - e[0]):
                continue
            sp = t - e[0]
            clean = chain is None or not (
                _war_covered(mask, e, c, sp)
                or xu_ordered(xrd, xor_, _runs, e[5], c))
            fl = _ewar_from(_ewar_pa(e, r), _kind(r), _ewar_ca(c), clean)
            if EDGE_SINK is not None and chain is not None:
                EDGE_SINK.append({"k": "war", "p": e[5], "c": c, "reg": r,
                                  "sp": sp, "fl": fl, "clean": clean,
                                  "pfs": e[2], "cfs": full_sig[c], "pos": None,
                                  **_role_rec("war", e[5], e[2], r, c, chain),
                                  "src": "earlier"})
            # no saturation acceptance: nothing shows a reader holding its overwriter
            if fl is not None and sp < fl:
                _put(("war", addrs[c], e[2], full_sig[c], r, sp, fl), e[5],
                     e[6])

    # the RAW tuples hold the timing law's descriptions of the two rows, which the law clamp
    # answers from, so every memo keyed by them keys what the clamp reads; the last
    # part is what an unsafe_rows lowering matches
    fixed_raw = floor_queries.prepare_fixed_raw(
        arch, _unsafe_rows, _lawf, unsafe, with_position=position_aware)

    def _raw_ca(r, c):
        kd = _kind(r)
        if chain is None:
            kr = None
        elif kd in ("R", "UR"):
            kr = kd
        elif r == gds[c]:
            kr = kd + (".G" if r == gonly[c] else ".GD")
        else:
            kr = kd + ".D"
        return (metas[c][2], kr, full_sig[c], roles[c][1].get(r, "?-1h0"),
                _ldesc(c, r, "c"), _unsafe_rows.Row((roles[c], texts[c])) if unsafe is not None else None)

    def _raw_pa(lw, r):
        p = lw[5]
        return (lw[1], lw[2], roles[p][0].get(r, "d-1h0"), _half(lw, r), _ldesc(p, r, "p"),
                _unsafe_rows.Row((roles[p], texts[p], r)) if unsafe is not None else None)

    def _raw_from(pa, kd, ca, clean, ch=None):
        if chain is None:
            return _raw_floor(floors, arch, pa[0], kd, ca[0], (pa[2], ca[3]), pa[1], ca[2])
        return fixed_raw((chain if ch is None else ch).raw, pa, kd, ca, clean)

    def _raw_fl(lw, r, c, clean, ch=None):
        return _raw_from(_raw_pa(lw, r), _kind(r), _raw_ca(r, c), clean, ch)

    def _dep_ca(cls, r, c):
        return (metas[c][2], full_sig[c],
                write_count(metas[c][1], r)
                if cls == "waw" and waw_regs else None,
                _unsafe_rows.Row((roles[c], texts[c])) if unsafe is not None else None)

    def _dep_pa(cls, e, r):
        p = e[5]
        return (e[1], e[2], _half(e, r) if cls == "waw" else 0,
                write_count(metas[p][1], r)
                if cls == "waw" and waw_regs else None,
                False, cls == "war" and r in asy[p],
                war_roles.get((p, r)) if war_roles and cls == "war" else None,
                _unsafe_rows.Row((roles[p], texts[p], r)) if unsafe is not None else None)

    write_floor, write_order = floor_queries.prepare_fixed_write(
        arch, floors, _dep_floor, _unsafe_rows if unsafe is not None else None, waw_regs, sb_waw_law, raise_to)

    def _order_from(psk, pfs, kd, ck, cfs, clean, ch=None):
        selected = chain if ch is None else ch
        return write_order(None if chain is None else selected.dep, psk, pfs, kd, ck, cfs, clean)

    def _dep_from(cls, pa, kd, ca, clean, ch=None, **role):
        selected = chain if ch is None else ch
        return write_floor(None if chain is None else selected.dep, cls, pa, kd, ca, clean,
                           use_position=ch is None, role=role if ch is None else None)

    def _war_kd(p, r):
        # a WAR against row p's guard read is dep()'s 'P.G' / 'UP.G' (the guard-read
        # class); a dual-use predicate evaluates both guard and data WAR and takes the max
        kd = _kind(r)
        if gonly is None or kd not in ("P", "UP"):
            return kd
        if r == gonly[p]:
            return kd + ".G"
        if gds is not None and r == gds[p]:
            return kd + ".GD"
        return kd

    def _warw_fl(p, psk, pfs, r, c, clean, **role):
        # the walk's WAR of the latest reader (half unset), raised for an async read
        kd = _war_kd(p, r)
        # a predicate row p reads as guard and operand: the operand read's WAR with its whole
        # role (no fall of an exclusive role applies), raised by the guard read's WAR
        dual = kd.endswith(".GD")
        if dual:
            kd = kd[:-3]
        if chain is None:
            fl = _dep_floor(floors, "war", arch, psk, metas[c][2], kd)
        else:
            signed = bool(war_roles) and (p, r) in war_roles
            if signed:
                role["role"] = war_roles[p, r]
            fl = chain.dep("war", arch, psk, metas[c][2], pfs, full_sig[c], clean,
                           kind=kd, **dpos(p, r, c), **role)
            if dual:
                guard = dict(role, role="G-1h0") if signed else role
                fl = raise_to(fl, chain.dep("war", arch, psk, metas[c][2], pfs, full_sig[c], clean,
                                            kind=kd + ".G", **dpos(p, r, c), **guard))
        if r in asy[p]:
            fl = raise_to(fl, _order_from(psk, pfs, kd, metas[c][2], full_sig[c], clean))
        return fl

    def _dep_fl(cls, e, r, c, clean, ch=None, **role):
        return _dep_from(cls, _dep_pa(cls, e, r), _war_kd(e[5], r) if cls == "war" else _kind(r),
                         _dep_ca(cls, r, c), clean, ch, **role)

    def _ewar_pa(e, r):
        # an async reader also carries its full sig, for its write order
        return (e[1], e_late[e[5]], e[2] if r in asy[e[5]] else None)

    def _ewar_ca(c):
        return (metas[c][2], full_sig[c])

    def _ewar_from(pa, kd, ca, clean):
        fl = earlier_war_floor(arch, pa[0], ca[0], kd, clean, pa[1], e_cap)
        if pa[2] is not None:
            fl = raise_to(fl, _order_from(pa[0], pa[2], kd, ca[0], ca[1], clean))
        return fl

    def _opq_clean(kind, o, e, cqc):
        return not (o < e[4] or (kind != "raw" and kind != "waw"
                                 and chain is not None
                                 and cq[e[5]] is not None
                                 and cqc == cq[e[5]]))

    _ifp = issue_floor_producers(arch)
    _ift = {k: issue_floors(arch, k) for k in _ifp}
    act_if = {}   # active issue-floor producers: key -> (row, issue time)
    # a cover holds only where every path from the producer runs its setter
    # and its wait
    pe = path_edges(metas, texts, addrs)
    _je = pe.je
    _reenter, _runs, _until = reach_rules(reach_for(_je))
    _covered, _war_cover = cover_rules(sets, _runs, ctrls, crq, crqg, cwr, cwo)
    def guard_facts():
        template = GuardMasks(texts, metas, 5, land=(d for _s, d in pe.je[0]))
        return (template.g, template.never, template.xl, template.pw, template.brk, template.land)
    gm = object.__new__(GuardMasks)
    gm.P = 5
    gm.g, gm.never, gm.xl, gm.pw, gm.brk, gm.land = barrier_flow.kept(
        lambda: ('verify_guards', facts_key(), tuple(pe.je[0])), guard_facts, lambda value: value)
    gm.reset()

    from predict_stall import _memo_arg

    # floor_bound's keys are the argument tuples _floor_of's floors read, so they hold every
    # part the floors answer from (the law's descriptions included) by construction.
    # The tuples' last part, what an unsafe_rows lowering matches, is left out: floor_bound
    # asks the unlowered base. _memo_arg keys a Units role by every position.
    def _pkey(p, r):
        e = (0, metas[p][2], full_sig[p], 7, 0, p, None)
        return (_memo_arg(_raw_pa(e, r)[:-1]), _memo_arg(_dep_pa("waw", e, r)[:-1]),
                rawnb[p], wawnb[p], _sb_pa(p, r) if rawnb[p] else None)

    def _ckey(cls, r, c):
        if cls == "waw":
            return (_memo_arg(_dep_ca("waw", r, c)[:-1]),)
        return (_memo_arg(_raw_ca(r, c)[:-1]), _sb_ca(r, c))

    def _floor_of(cls, p, r, c, clean):
        e = (0, metas[p][2], full_sig[p], 7, 0, p, None)
        m = (_raw_fl(e, r, c, clean, base) if cls == "raw"
             else _dep_fl("waw", e, r, c, clean, base))
        if (rawnb if cls == "raw" else wawnb)[p]:
            # the barrier-free window above does not ask the law
            law = (_sb_law if cls == "raw" else _sbw_law)(p, c, r)
            if law is not None and (m is None or law > m):
                m = law
        return m

    _hb = floor_bound(metas, _floor_of, _ckey, _pkey)

    def _alive(e, r):
        return t - e[0] < _hb(e[5], r)

    def _w_check(cls, r, dd):
        # row i's RAW read (cls "raw") or WAW write of r against each open window: a
        # scoreboarded law producer's law, else the floor, which a
        # saturated window meets only behind an interlocked producer (_sat_refuses)
        raw = cls == "raw"
        for lw in last_w.get(r, ()):
            if (lw[3] != 7 and not (rawnb if raw else wawnb)[lw[5]]) or (dd and (lw[5], lw[0]) in dd):
                continue
            marker = raw and (lw[5], addrs[i], r) in needed_rawfl
            if outside_window(lw[5], i) and not marker:
                continue
            if not needs_window(lw[5], lw[6], i, t - lw[0]):
                # A non-crossing RAW can suppress the contract record of the
                # same pair on another path. Keep those markers exactly.
                if not marker:
                    continue
            sp = t - lw[0]
            if lw[3] != 7:
                fl = (_sb_law if raw else _sbw_law)(lw[5], i, r)
                if fl is not None and sp < fl:
                    _put((cls, addrs[i], lw[2], full_sig[i], r, sp, fl), lw[5], lw[6])
                continue
            clean = chain is None or not (i < lw[4] or _covered(watdb, lw[5], cq[lw[5]], t, i))
            fl = _raw_fl(lw, r, i, clean) if raw else _dep_fl("waw", lw, r, i, clean)
            if EDGE_SINK is not None and chain is not None:
                rec = {"k": cls, "p": lw[5], "c": i, "reg": r, "sp": sp, "fl": fl,
                       "clean": clean, "pfs": lw[2], "cfs": full_sig[i],
                       "pos": list(_rpos(lw[5], i, r)) if raw and position_aware else None}
                if not raw:
                    rec.update(_role_rec("waw", lw[5], lw[2], r, i, chain))
                _sink_edge(rec, chain, partial(_raw_fl, lw, r, i, clean) if raw else partial(
                    _dep_fl, "waw", lw, r, i, clean, **drole("waw", lw[5], r, i)))
            if fl is not None and sp < fl and not (
                    chain is not None and lw[6] is None
                    and sp >= _sat_spacing(ctrls, lw[5], i)
                    and not (_sat_refuses(arch, lw[2], full_sig[i], texts[i], r) if raw
                             else _sat_waw_refuses(arch, lw[2], full_sig[i]))):
                _put((cls, addrs[i], lw[2], full_sig[i], r, sp, fl), lw[5], lw[6])

    rd_rows, wr_rows = {}, {}
    for c_, m_ in enumerate(metas):
        for rows_, regs_ in ((rd_rows, m_[0]), (wr_rows, m_[1])):
            for r_ in regs_:
                rows_.setdefault(r_, []).append(c_)
    # an async reader's earlier-reader window holds until its write order is met, so the
    # horizon reaches the largest floor that order charges (== repair_schedule)
    for p_, rs_ in enumerate(asy):
        for r_ in rs_:
            for c_ in wr_rows.get(r_, ()):
                for clean_ in (True, False):
                    hz = raise_to(hz, _ewar_from(
                        _ewar_pa((0, metas[p_][2], full_sig[p_], 7, 0, p_, None), r_),
                        _kind(r_), _ewar_ca(c_), clean_))
    # Only a window that can charge enters the scan.  The row memo keys by
    # rows only where every sig is a plain str.
    ofl = {} if isinstance(chain, _MemoChain) and all(
        type(m_[2]) is str for m_ in metas) and all(
        type(f_) is str for f_ in full_sig) else None
    # By consumer form (== repair's opaque scan, _opq_form_key)
    import predict_stall as _ps
    vforms = {}

    def _vforms(kind, r):
        g = vforms.get((kind, r))
        if g is None:
            g = vforms[(kind, r)] = _ps.consumer_forms(
                (rd_rows if kind == "raw" else wr_rows).get(r, ()), r,
                lambda c: metas[c][0] if kind == "raw" else metas[c][1],
                lambda c: ((_raw_ca(r, c), _sb_ca(r, c)) if kind == "raw" else
                           _ewar_ca(c) if kind == "war_e" else _dep_ca(kind, r, c)),
                cq if kind in ("war", "war_e") else None)
        return g

    # stallwalk_native (SASS_NATIVE_WALK, on by default, 0 is off) runs the passes and
    # the opaque scan in Rust and asks the floors of these functions
    def _native_ctx():
        return {
            "metas": metas, "texts": texts, "ctrls": ctrls, "stalls": stalls,
            "full_sig": full_sig, "gm": gm, "pe": pe, "addrs": addrs,
            "arch": arch, "chain": chain, "cq": cq, "cqs": cqs, "crq": crq,
            "crqs": crqs, "crqr": crqr, "crqg": crqg, "cwr": cwr, "cwo": cwo,
            "xrd": xrd, "xor_": xor_, "nosb": nosb, "rawnb": rawnb,
            "wawnb": wawnb, "_sbw_pa": _sbw_pa, "_sbw_law": _sbw_law,
            "e_bind": e_bind, "e_grd": e_grd, "e_late": e_late,
            "e_cap": e_cap, "skips": skips, "hz": hz, "_ifp": _ifp,
            "_ift": _ift, "_raw_pa": _raw_pa, "_raw_ca": _raw_ca,
            "_dep_pa": _dep_pa, "_dep_ca": _dep_ca, "_sb_pa": _sb_pa,
            "_sb_ca": _sb_ca, "_ewar_pa": _ewar_pa, "_ewar_ca": _ewar_ca,
            "_pkey": _pkey, "_vforms": _vforms, "_raw_fl": _raw_fl, "_dep_fl": _dep_fl,
            "_war_kd": _war_kd, "_sb_law": _sb_law, "_hb": _hb, "_ckey": _ckey,
            "_floor_of": _floor_of,
            # the walk's two WAR floors, as the Python walk asks them (K_WARW, K_EWAR)
            "_warw_fl": lambda p, r, c, clean: _warw_fl(p, metas[p][2], full_sig[p], r, c,
                                                        clean),
            "_ewar_fl": lambda p, r, c, clean: _ewar_from(
                _ewar_pa((0, metas[p][2], full_sig[p], 7, 0, p, None), r), _kind(r),
                _ewar_ca(c), clean),
            "active_rows": None if source_window is None else source_window.rows,
            "needed_rawfl": needed_rawfl,
            "erep": lambda p: (0, metas[p][2], full_sig[p], 7, 0, p, None)}

    _nat_mode, _nat, _nat_only = _native_mode(), None, False
    if _nat_mode != "0":
        import stallwalk_native as _swn
        if ofl is None or not _ps._REPAIR_FORMS or not _MemoChain.fits(chain._chain, unsafe):
            _nat_why = "gate: no stock chain, floor memo or form scan here"
        else:
            _nat, _nat_why = _swn.verify_walk(_native_ctx())
        _swn.note(_nat_mode, "verify_kernel", _nat_why)
        _nat_only = _nat is not None and not _nat_mode.startswith("shadow")
    back_in = {}
    for _pass in range(0 if _nat_only else path_passes(pe)):
      haz = []
      t = 0
      for d in (last_w, last_r, prior_r, _sup, act_if):
          d.clear()
      last_set[:], last_set_t[:] = [-1] * 6, [0] * 6
      last_set_q[:], last_set_rq[:] = [None] * 6, [None] * 6
      gm.reset()
      pend, back_out, opq_at = {}, {}, []
      prune_at = hz
      for i in range(n):
        gm.enter(i)
        if i in pend or i in back_in:
            for hops, back in ((pend.pop(i, ()), False), (back_in.get(i, ()), True)):
                for snap, hop in hops:
                    join_state(t, snap, hop, back, last_w, last_r, prior_r,
                               _sup, last_set, last_set_t, 5, 4, hz)
        if prune_at is not None and t >= prune_at:
            prune_prior(prior_r, t, hz)
            prune_at = t + max(hz, 1)
        reads, writes, sk, root, barrier = metas[i]
        wrtdb, readb, watdb = ctrls[i][2], ctrls[i][3], ctrls[i][4]
        if act_if:
            # issue floors (== repair_schedule): no register dependency, e.g.
            # BAR's ordering or a MUFU 64H helper holding the XU pipe
            for _k, (_pi, _pt) in list(act_if.items()):
                bf = _ift[_k].floor_for(root)
                if bf and t - _pt < bf:
                    _put(("bar", addrs[i], _k, full_sig[i], "", t - _pt, bf), _pi)
                if t - _pt >= _ift[_k].max:
                    del act_if[_k]
        _pk = full_sig[i] if full_sig[i] in _ifp else (root if root in _ifp else None)
        if _pk is not None:
            act_if[_pk] = (i, t)
        if act_if and root in ISSUE_FLOOR_BREAKS:
            # Flow break: every active floor is paid by the next issue.  The
            # word before a leader falls through: every jump to the leader paid
            # at its jump, and charging here too refused NVIDIA's words.
            for _k, (_pi, _pt) in list(act_if.items()):
                if t + stalls[i] - _pt < _ift[_k].brk:
                    _put(("bar", addrs[i], _k, full_sig[i], "", t + stalls[i] - _pt,
                          _ift[_k].brk), _pi)
                del act_if[_k]
        floor_consumer = source_window is None or i in source_window.rows
        for r in (reads if not gm.never[i] and (floor_consumer or addrs[i] in marker_consumers) else ()):
            _w_check("raw", r, gm.dead(i, r))
        for r in (writes if not gm.never[i] and floor_consumer else ()):
            _w_check("waw", r, gm.dead(i, r))
            for lr in last_r.get(r, ()):
                if lr[3] != 7:
                    continue
                if outside_window(lr[5], i):
                    continue
                if not needs_window(lr[5], lr[6], i, t - lr[0]):
                    continue
                sp = t - lr[0]
                # a cover of this reader covers no earlier one
                clean = chain is None or not (_war_covered(watdb, lr, i, sp)
                                              or xu_ordered(xrd, xor_, _runs, lr[5], i))
                war = partial(_warw_fl, lr[5], lr[1], lr[2], r, i, clean)
                fl = war()
                if EDGE_SINK is not None and chain is not None:
                    _sink_edge({"k": "war", "p": lr[5], "c": i, "reg": r, "sp": sp,
                                "fl": fl, "clean": clean, "pfs": lr[2], "cfs": full_sig[i],
                                "pos": None, **_role_rec("war", lr[5], lr[2], r, i, chain)},
                               chain, partial(war, **drole("war", lr[5], r, i)))
                # no saturation acceptance (as _war_prior)
                if fl is not None and sp < fl:
                    _put(("war", addrs[i], lr[2], full_sig[i], r, sp, fl), lr[5], lr[6])
            if r in prior_r:
                _war_prior(r, i, sk, watdb)
        if not skips[i]:
            drop_readers(i, writes, prior_r, last_r, _sup, _reenter, 5)
        if chain is not None and watdb != 0:
            extend_covers(i, watdb, t, last_w, last_r, prior_r, sets, (cq, crq, crqg),
                          _covered, _war_cover, _until, 5, 4)
        set_barriers(i, t, wrtdb, readb, sets, None if cqs is None else cqs[i],
                     None if crqs is None else crqs[i], None if crqr is None else crqr[i])
        # A guarded write may not happen, so earlier writers keep their
        # windows beside its own, bar those GuardMasks proves dead.
        for r in writes:
            last_w[r] = gm.write(
                i, r, last_w.get(r), (t, sk, full_sig[i],
                                      7 if (nosb is not None and nosb[i])
                                      else wrtdb, 0, i, None), skips[i],
                _alive)
        gm.preds(i)
        if gm.brk[i]:
            gm.cut()
        # not the bank read
        for r in (war_reads(reads) if not gm.never[i] else ()):
            queue_read(r, i, last_r, prior_r, _sup, 5, 4, 3, t, hz, e_bind,
                       e_grd)
            last_r[r] = ((t, sk, full_sig[i], readb, 0, i, None),)
        t += stalls[i]
        if i in pe.src:
            snap = snapshot_windows(t, last_w, last_r, prior_r, _sup, last_set, last_set_t, hz)
            snap, _ew = edge_snapshot(snap, i, war_reads(reads), 5), {}
            for dst_, ds_ in ((pend, pe.fwd.get(i, ())), (back_out, pe.back.get(i, ()))):
                for d in ds_:
                    w = edge_windows(snap, pe.flt.get((i, d)), 5, _ew)
                    if w is not None:
                        dst_.setdefault(d, []).append((w, (i, d)))
            if i in pe.opq:
                opq_at.append((i, snap))
        if i in pe.ends:
            for d in (last_w, last_r, prior_r, _sup):
                d.clear()
      if not back_out or _canon_back(back_out) == _canon_back(back_in):
          break
      back_in = back_out
    else:
        if not _nat_only:
            _put(("path", addrs[0] if addrs else 0, "", "", "", 0, 1), None)
    # An opaque edge may land on any row: each window open at its source meets
    # every later reader or writer of its register as the next issue, covered
    # only by a wait the walk to the source ran or pipe order.
    # (== repair_schedule)
    vfl, by_form = {}, ofl is not None and _ps._REPAIR_FORMS
    for o, snap in (() if _nat_only else opq_at):
        t0 = snap[0]
        marker_producers = {p for p, _addr, _r in needed_rawfl}
        def candidate(e, raw=False):
            return (not outside_window(e[5], o)
                    and needs_window(e[5], e[6], o + 1, t0 - e[0])) or (
                raw and e[5] in marker_producers)
        lw_r = _opq_keep(snap[1], lambda e: (e[3] == 7 or rawnb[e[5]]) and candidate(e, True))
        lw_o = _opq_keep(snap[1], lambda e: (e[3] == 7 or wawnb[e[5]]) and candidate(e))
        lr_o, pr_o = (_opq_keep(d, lambda e: e[3] == 7 and candidate(e))
                      for d in (snap[2], snap[3]))
        if by_form:
            out = []
            for kb, kind, d in ((0, "raw", lw_r), (1, "waw", lw_o),
                                (2, "war", lr_o), (3, "war_e", pr_o)):
                kout = "war" if kind == "war_e" else kind
                for r, es in d.items():
                    forms = _vforms(kind, r)
                    for w, e in enumerate(es):
                        sp = t0 - e[0]
                        for fi, (ca, cqc, rows) in enumerate(forms):
                            if focus is not None and not any(needs_window(
                                    e[5], (e[6], (o, c)), c, sp) for c, _q in rows):
                                if kind != 'raw' or not any(
                                        (e[5], addrs[c], r) in needed_rawfl for c, _q in rows):
                                    continue
                            if e[3] != 7:
                                fk = ("law", kind, r, fi, e[5])
                                fl = vfl.get(fk, vfl)
                                if fl is vfl:
                                    fl = vfl[fk] = (
                                        _sb_from(_sb_pa(e[5], r), ca[1])
                                        if kind == "raw" else
                                        _sbw_from(_sbw_pa(e[5]), _kind(r), ca))
                            else:
                                clean = _opq_clean(kind, o, e, cqc)
                                fk = (kind, r, fi, e[1], e[2], e[5], clean)
                                fl = vfl.get(fk, vfl)
                                if fl is vfl:
                                    fl = vfl[fk] = (
                                        _raw_from(_raw_pa(e, r), _kind(r),
                                                  ca[0], clean)
                                        if kind == "raw" else
                                        _ewar_from(_ewar_pa(e, r), _kind(r), ca,
                                                   clean)
                                        if kind == "war_e" else
                                        _dep_from(kind, _dep_pa(kind, e, r),
                                                  _war_kd(e[5], r) if kind == "war"
                                                  else _kind(r), ca, clean))
                            if fl is None or not sp < fl:    # (the scan's own test)
                                continue
                            for c, q in rows:
                                out.append((c, kb, q, w, (
                                    (kout, addrs[c], e[2], full_sig[c], r,
                                     sp, fl), e[5], (e[6], (o, c)))))
            out.sort(key=_ps._opq_order)
            for x in out:
                _put(*x[4])
            continue
        for c in _opaque_rows(n, lw_r, lr_o, pr_o, rd_rows, wr_rows,
                              lw_o):
            rc, wc = metas[c][0], metas[c][1]
            for kind, rs, d in (("raw", rc, lw_r), ("waw", wc, lw_o), ("war", wc, lr_o),
                                ("war_e", wc, pr_o)):
                kout = "war" if kind == "war_e" else kind   # an earlier reader: physical
                for r in rs:
                    for e in d.get(r, ()):
                        if e[3] != 7 and not ((kind == "raw" and rawnb[e[5]]) or
                                              (kind == "waw" and wawnb[e[5]])):
                            continue
                        if not needs_window(e[5], (e[6], (o, c)), c, t0 - e[0]):
                            if kind != 'raw' or (e[5], addrs[c], r) not in needed_rawfl:
                                continue
                        sp = t0 - e[0]
                        if e[3] != 7:
                            fl = (_sb_law(e[5], c, r) if kind == "raw"
                                  else _sbw_law(e[5], c, r))
                        else:
                            clean = _opq_clean(kind, o, e,
                                               cq[c] if chain is not None else None)
                            if kind == "war_e":
                                fl = _ewar_from(_ewar_pa(e, r), _kind(r), _ewar_ca(c), clean)
                            elif ofl is not None:
                                k_ = (kind, e[1], e[2], e[5], r, c, clean)
                                fl = ofl.get(k_, ofl)
                                if fl is ofl:
                                    fl = ofl[k_] = (_raw_fl(e, r, c, clean) if kind == "raw"
                                                    else _dep_fl(kind, e, r, c, clean))
                            else:
                                fl = (_raw_fl(e, r, c, clean) if kind == "raw"
                                      else _dep_fl(kind, e, r, c, clean))
                        if fl is not None and sp < fl:
                            _put((kout, addrs[c], e[2], full_sig[c], r, sp, fl),
                                 e[5], (e[6], (o, c)))

    if _nat is not None:
        def _nat_records(rawfl):
            h = []
            for _recs in _nat.passes:
                h = []
                for rec, prod, route in _recs:
                    _put_to(h, rawfl, rec, prod, route)
            if _nat.path:
                _put_to(h, rawfl, ("path", addrs[0] if addrs else 0, "", "", "", 0, 1),
                        None, None)
            for rec, prod, route in _nat.opaque:
                _put_to(h, rawfl, rec, prod, route)
            return h
        if _nat_only:
            haz = _nat_records(_rawfl)
        else:
            _rfn = {}
            _hn = _nat_records(_rfn)
            if not (_swn.native_lib.records_equal(haz, _hn) and _rfn == _rawfl):
                _swn.report_mismatch("verify_kernel", haz, _hn,
                                     (arch, metas, addrs, stalls, ctrls,
                                      full_sig, texts))
                if _nat_mode == "shadow-strict":
                    raise AssertionError("stallwalk shadow-strict: verify_kernel "
                                         "differs from the native walk")
    final = _native_ctx()
    final.update(floors=floors, roles=roles, unsafe=unsafe)
    return _finish_walk(final, haz, _rawfl, focus=focus, source_window=source_window,
                        contracts=contracts, needed_rawfl=needed_rawfl,
                        with_prod=with_prod, with_route=with_route,
                        ldgsts_fill=ldgsts_fill, contract_guard=contract_guard)


def _finish_walk(c, haz, rawfl, *, focus, source_window, contracts, needed_rawfl,
                 with_prod=False, with_route=False, ldgsts_fill=True, contract_guard=False):
    """Append the common loop, contract and LDGSTS checks to a complete walk.

    ``rawfl`` includes RAW maxima from every settled pass, including records
    discarded when the final pass replaced its hazards. Both the Python walk
    and a floor-free native plan use those markers for contract suppression.
    """
    arch, metas, addrs, stalls, ctrls, full_sig, floors, texts = (
        c[k] for k in ('arch', 'metas', 'addrs', 'stalls', 'ctrls', 'full_sig', 'floors', 'texts'))
    chain, roles, unsafe = (c[k] for k in ('chain', 'roles', 'unsafe'))
    e_late, e_bind, e_grd, e_cap, cq, cqs, crq, crqs, crqr, crqg, cwr, cwo, xrd, xor_, nosb = (
        c[k] for k in ('e_late', 'e_bind', 'e_grd', 'e_cap', 'cq', 'cqs', 'crq', 'crqs', 'crqr',
                       'crqg', 'cwr', 'cwo', 'xrd', 'xor_', 'nosb'))
    n = len(metas)
    _rawfl = rawfl

    def outside_window(p, c):
        return source_window is not None and (p not in source_window.rows or c not in source_window.rows)

    def _put(rec, prod, route=None, cls=tuple):
        if rec[0] in ('raw', 'raw-loop') and prod is not None:
            key = (prod, rec[1], rec[4])
            if rec[6] is not None and rec[6] > rawfl.get(key, -1):
                rawfl[key] = rec[6]
        haz.append(cls(rec + ((prod, route) if with_route else (prod,) if with_prod else ())))
    # Loop-carried windows over loop_walk_bodies' loops, on the pooled floors
    # (a RAW edge raised by the chain's RAW stack); the path passes carried
    # every other loop.  The wrapped spacing is
    # the min-path one.  No saturation acceptance: a loop floor beyond the
    # body's capacity refuses.
    pooled = floors if chain is None else chain.full
    er = (e_late, e_bind, e_grd, e_cap)
    # a wait on the wrapped window covers it
    ltok = None if chain is None else (cq, cqs, crq, crqs, crqr, crqg, cwr,
                                       cwo)
    lxu = None if chain is None else (xrd, dict(xor_))
    for h, b in loop_walk_bodies(metas, texts, addrs):
        if focus is not None and not h <= focus <= b:
            body_addrs = set(addrs[h:b + 1]) if needed_rawfl else set()
            if not any(h <= p <= b and a in body_addrs for p, a, _r in needed_rawfl):
                continue
        tgt = loop_targets(h, b, metas, texts, addrs)
        charge = None
        if focus is not None:
            def charge(cls, p, x, r):
                # A simple wrapped path charges p..b then h..x. A contract
                # can name a union of CFG paths, so preserve its RAW markers
                # even when this particular wrapped path misses the junction.
                return ((h <= focus <= b and (tgt or p <= focus or focus < x)
                         and not outside_window(p, x))
                        or (cls == "raw" and (p, addrs[x], r) in needed_rawfl))
        pm, sm, always = loop_min_paths(h, b, stalls, metas, texts, addrs,
                                        tgt)
        for x, prev, fl, cls, r, flc, _src in loop_edges(
                h, b, metas, texts, ctrls, arch, pooled, tgt, roles,
                full_sig, er, nosb, unsafe, chain=chain, charge=charge):
            sp = sm[prev] + pm[x]
            if sp >= fl:
                continue
            if flc != fl and ltok is not None and loop_covered(
                    cls, prev, x, h, b, tgt, always, stalls, ctrls, ltok,
                    lxu):
                fl = flc
            if fl is not None and sp < fl:
                _put((cls + "-loop", addrs[x], full_sig[prev], full_sig[x],
                      r, sp, fl), prev)
    if contract_guard:
        cst = [(stalls[i],) + tuple(ctrls[i][1:]) for i in range(n)]
        for w, c, r, d, ct, rows, span in (contracts if contracts is not None else
                contract_violations(arch, texts, metas, full_sig, cst, addrs)):
            if _rawfl.get((w, addrs[c], r), -1) >= ct:
                continue
            # unsafe_measured: a whitelisted pair is below the contract on purpose
            if _unsafe_rows.contract_exempt(unsafe, arch, full_sig[w], full_sig[c],
                                            _kind(r), roles[w], roles[c], r, d,
                                            texts=(texts[w], texts[c])):
                continue
            if span is None and all(stalls[j] >= 15 for j in rows) and not \
                    _sat_refuses(arch, full_sig[w], full_sig[c], texts[c], r):
                continue
            _put(("raw", addrs[c], full_sig[w], full_sig[c], r, d, ct), w,
                 None if span is None or span == list(range(w, c))
                 else RowsRoute(span), ContractRecord)
    if ldgsts_fill:
        for rec in ldgsts_fill_records(arch, texts, addrs, full_sig, metas):
            _put(rec, None)
    return haz

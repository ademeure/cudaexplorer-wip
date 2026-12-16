"""repair_schedule's helpers: the Python walk's checkpoints, the contract and
loop-carried passes after it, and the per-arch root sets it reads."""

import contextlib
import contextvars
import functools

import silicon_rules
import unsafe_rows as _unsafe_rows
from analyze_deps import kind_of as _kind, roles_cached
from contract_guard import contract_refresh, contract_violations
from law_windows import xu_order_rows
from mine_floors_strict import full_sig
from sched_constraints import Infeasibility
from stall_floors import earlier_reader_rows, earlier_war_cap
from stall_loops import (
    loop_covered, loop_edges, loop_min_paths, loop_targets, loop_walk_bodies, loop_window_rows)
from stall_reasons import _LB_KINDS


def _lst_after(entries, t, ls0, lst0):
    """The scoreboard set times after the backward-edge joins at a row (join_state's
    rule)."""
    lt = list(lst0)
    for snap, _hop in entries:
        sh = t - snap[0]
        ls, lst = snap[5], snap[6]
        for b in range(6):
            if ls[b] == ls0[b] and lst[b] + sh > lt[b]:
                lt[b] = lst[b] + sh
    return lt


def _dirty_regs(old, new, ctl=None):
    """The registers whose backward-edge joins differ between two passes, or
    None when anything else differs and the next pass must walk every register."""
    if old.keys() != new.keys():
        return None
    regs = set()
    for d, a in new.items():
        b = old[d]
        if len(a) != len(b):
            return None
        setters = False
        for (sa, ha), (sb, hb) in zip(a, b):
            if ha != hb:
                return None
            if sa is sb:
                continue
            ta, tb = sa[0], sb[0]
            if sa[5] != sb[5] or tuple(ta - x for x in sa[6]) != \
                    tuple(tb - x for x in sb[6]):
                setters = True
            for k in (1, 2, 3):
                da, db = sa[k], sb[k]
                same_t = ta == tb
                if same_t and da == db:
                    continue
                for r in da.keys() | db.keys():
                    if r in regs:
                        continue
                    ea, eb = da.get(r), db.get(r)
                    if same_t and (ea is eb or ea == eb):
                        continue
                    if (ea is None) != (eb is None) or ea is not None and (
                            len(ea) != len(eb) or any(
                                x[1:] != y[1:] or ta - x[0] != tb - y[0]
                                for x, y in zip(ea, eb))):
                        regs.add(r)
            regs.update([r for r in sa[4].keys() | sb[4].keys() if sa[4].get(r) != sb[4].get(r)])
        if setters:
            c = ctl.get(d) if ctl is not None else None
            if c is None or _lst_after(a, *c) != _lst_after(b, *c):
                return None
    return regs or None


def _restrict_snap(snap, regs):
    return (snap[0],) + tuple({r: d[r] for r in regs if r in d}
                              for d in snap[1:5]) + snap[5:]


def _merge_snap(prev, part, regs):
    """``prev`` with ``regs``' windows from ``part``.  Both are one row under the same
    stalls, so a clock or setter mismatch is a bug and refuses."""
    if prev[0] != part[0] or prev[5] != part[5] or prev[6] != part[6]:
        raise AssertionError("repair_schedule: a register-only pass met a "
                             "source whose clock or setters moved")
    out = [prev[0]]
    for k in (1, 2, 3, 4):
        d = dict(prev[k])
        pk = part[k]
        for r in regs:
            if r in pk:
                d[r] = pk[r]
            else:
                d.pop(r, None)
        out.append(d)
    return tuple(out) + prev[5:]


def _last_pass_ckpts(cks, old, new):
    """The last pass's checkpoints before the first target whose joins differ."""
    lim = _back_in_limit(old, new, cks[-1][0] + 1)
    return [c for c in cks if c[0] <= lim]


def _snap_join_key(snap):
    """What join_state reads of one backward-edge snapshot, with elapsed times."""
    t0, lw, lr, pr, sp, ls, lst = snap
    return (tuple({r: tuple((t0 - e[0],) + tuple(e[1:]) for e in es)
                   for r, es in d.items()} for d in (lw, lr, pr)),
            sp, tuple(ls), tuple(t0 - x for x in lst))


def _back_in_limit(old, new, kmax):
    """The first target row d < kmax whose joined entries differ, else kmax: a
    checkpoint at row k holds the joins of the targets before k."""
    for d in sorted(set(old) | set(new)):
        if d >= kmax:
            break
        a, b = old.get(d, ()), new.get(d, ())
        if len(a) != len(b) or any(
                ha != hb or (sa is not sb and sa != sb and _snap_join_key(sa) != _snap_join_key(sb))
                for (sa, ha), (sb, hb) in zip(a, b)):
            return d
    return kmax


def _gm_save(gm):
    return (dict(gm.pgen), dict(gm.born),
            {r: {k: set(v) for k, v in ms.items()}
             for r, ms in gm.masks.items()},
            {p: set(v) for p, v in gm.bypred.items()})


def _gm_load(gm, st):
    # copied through _gm_save, so the checkpoint's sets stay unshared
    gm.pgen, gm.born, gm.masks, gm.bypred = st
    gm.pgen, gm.born, gm.masks, gm.bypred = _gm_save(gm)


def _reconcile_stall_ledger(preds, xb0, xb1):
    """Record the exact-baseline guard's post-ledger moves so the ledger explains the
    shipped stall."""
    from predict_stall import _call_state
    log = _call_state().REASON_LOG
    for i in range(len(preds)):
        if xb1[i] > xb0[i]:
            log.add(i, "exact-baseline", xb1[i], kind="RAISE",
                    note="exact-mode baseline guard: a floor lift shortened a "
                         "downstream stall; never undercut exact mode")
        elif xb1[i] < xb0[i]:
            # NVIDIA's own value is below the conservative floor: it over-stalled here
            for r in log.stall[i]:
                if r.kind in _LB_KINDS and r.value > xb1[i]:
                    r.value = xb1[i]
            log.add(i, "exact-baseline", xb1[i], kind="RAISE",
                    note="exact-mode baseline corrected this slot to NVIDIA's "
                         "own value (the conservative floor over-stalled here)")


def fill_stages(constraints, span):
    """The (raise pinned, relax caps) stages a deficit fill takes (O6): free rows within
    their yield caps; under constraints, raisable pinned rows when ``span`` has a free
    row, then free rows up to 15 (a free row's yield bit is the fill's own choice)."""
    stages = [(False, False)]
    if constraints is not None:
        if constraints.stall_raise is not None and any(
                not constraints.stall_pinned(k) for k in span):
            stages.append((True, False))
        stages.append((False, True))
    return stages


def stall_room(j, preds, caps, constraints, raise_pinned, relax):
    """How far row j's stall may rise in one fill stage."""
    if constraints is not None and constraints.stall_pinned(j) \
            and not (raise_pinned and constraints.stall_raisable(j)):
        return 0
    return (15 if relax else caps[j]) - preds[j]


def absorb(preds, rows, deficit, caps, constraints, stages):
    """Raise ``rows``' stalls, the last row first, stage by stage, until ``deficit`` is
    covered.  Returns the deficit left and the raises, as (row, add, new stall)."""
    raises = []
    for raise_pinned, relax in stages:
        for j in reversed(rows):
            if deficit <= 0:
                return deficit, raises
            room = stall_room(j, preds, caps, constraints, raise_pinned, relax)
            if room > 0:
                add = min(room, deficit)
                preds[j] += add
                deficit -= add
                raises.append((j, add, preds[j]))
    return deficit, raises


def record_absorbs(raises, layer, cause, note):
    """The reasons ledger's ABSORB record of each raise; ``cause``'s "add" takes the
    raise's own (the key keeps its place)."""
    from predict_stall import _call_state
    log = _call_state().REASON_LOG
    for j, add, value in raises:
        log.add(j, layer, value, kind="ABSORB", applied=True, cause={**cause, "add": add},
                note=note)


def _repair_contract(tbl, texts, preds, metas, ctrls, addrs, caps,
                     constraints=None):
    """Raise-only contract pass: space every read NVIDIA's STRONG contract bounds, so a
    table whose verify runs the contract guard never hands verify a window it refuses.
    GUARD_LAW stands in where no contract exists.  A deficit goes first to rows
    every counted path runs, nearest the reader; a constrained fill records an
    Infeasibility (rule "contract") when the free rows cannot absorb it.  A linear read
    saturated at 15 is accepted only behind an interlocked producer
    (stall_rows.SAT_INTERLOCKED), as verify accepts it."""
    from predict_stall import _call_state
    if not getattr(tbl, "contract_guard", False) or not preds:
        return preds
    import verify_schedule as _vsl
    n = len(preds)
    if addrs is None:
        addrs = [16 * i for i in range(n)]
    _unsafe = getattr(getattr(tbl, "pair_floors", None), "unsafe", None)
    fsc = getattr(tbl, "_fsig_cache", None)
    if fsc is None or len(fsc) != n:
        fsc = [full_sig(t) for t in texts]
    contract_refresh()
    retired = set()
    for _round in range(64):
        cst = [(preds[i],) + tuple(ctrls[i][1:]) for i in range(n)]
        viols = []
        for v in contract_violations(tbl.arch, texts, metas, fsc, cst, addrs):
            w, c, r, _d, _ct, rows, span = v
            if (w, c, r) in retired:
                continue
            if _unsafe and _unsafe_rows.contract_exempt(
                    _unsafe, tbl.arch, fsc[w], fsc[c], _kind(r),
                    roles_cached(texts[w]), roles_cached(texts[c]), r, _d,
                    texts=(texts[w], texts[c])):
                continue  # unsafe_measured's lowered pair keeps its own floor
            if span is None and all(preds[j] >= 15 for j in rows) and not \
                    _vsl._sat_refuses(tbl.arch, fsc[w], fsc[c], texts[c], r):
                continue  # saturated: verify accepts it
            viols.append(v)
        if not viols:
            break
        added = [0] * n
        for w, c, r, d, ct, rows, span in viols:
            need = ct - d - sum(added[j] for j in rows)
            if need <= 0:
                continue
            stages = fill_stages(constraints, rows + [c])
            deficit, raises = absorb(preds, rows, need, caps, constraints, stages)
            if deficit > 0 and span:
                # off the linear rows: one more row a path can run; the next round
                # re-walks
                for st in stages:
                    j = next((j for j in reversed(span) if j not in rows
                              and stall_room(j, preds, caps, constraints, *st) > 0), None)
                    if j is not None:
                        raises += absorb(preds, [j], deficit, caps, constraints, [st])[1]
                        break
            for j, add, _v in raises:
                added[j] += add
            if _call_state().REASONS:
                record_absorbs(raises, "floor:raw", {
                    "prod": w, "cons": c, "reg": r, "dep": "RAW", "floor": ct, "add": 0,
                    "prod_root": metas[w][3], "cons_root": metas[c][3], "src": "contract"},
                    "RAW on %s #%d->#%d needs spacing >= %d (NVIDIA's STRONG contract)"
                    % (r, w, c, ct))
            if deficit > 0 and not raises:
                retired.add((w, c, r))
                if constraints is not None:
                    constraints.infeasibilities.append(Infeasibility(
                        rule="contract", i=w, j=c, floor=ct,
                        achieved=ct - deficit, reg=r,
                        note="NVIDIA's STRONG contract for %s -> %s is %d; "
                             "the free rows its paths run cannot reach it"
                             % (fsc[w], fsc[c], ct)))
    return preds


def _loop_texts(a, texts, metas, addrs, covers):
    """What _repair_loop_carried reads from the program alone: the loop bodies, roles, full sigs, earlier
    readers and, with a pair-floor chain (``covers``), the cover tokens and XU orderers. Kept for the
    share scope (barrier_flow.kept), since every repair of one kernel's apply walks the same program;
    the key holds the texts, the metas with their set types, the addresses, the arch and the CFG
    context's landings and traps."""
    import barrier_flow

    def key():
        from sass_sched import cfg as _scfg
        seq = barrier_flow._seq
        return ("repair_loop_texts", a, seq(texts), _metas_key(metas), seq(addrs), covers,
                _scfg.context_key())

    def compute():
        import verify_schedule as _vs
        bodies = loop_walk_bodies(metas, texts, addrs)
        if not bodies:
            return bodies, None, None, None, None, None, None
        roles_l = [roles_cached(t) for t in texts]
        fsl = [full_sig(t) for t in texts]  # full sigs
        er = earlier_reader_rows(a, metas, texts) + (earlier_war_cap(),)
        # A wait on the wrapped window covers it
        ltok = lxu = lnosb = None
        if covers:
            _ct = _vs.cover_tokens(a, texts, metas)
            ltok, lnosb = _ct[:6] + _ct[7:9], _ct[6]   # nosb: a value-no-op barrier
            _xrd, _xor = xu_order_rows(a, texts)
            lxu = (_xrd, dict(_xor))
        return bodies, roles_l, fsl, er, ltok, lnosb, lxu
    return barrier_flow.kept(key, compute, lambda x: x)


def _metas_key(metas):
    """``metas`` as a key part: each row with its read and write sets' types, since a RegSet and a
    plain tuple of the same registers compare equal but answer set operations differently."""
    import barrier_flow
    if type(metas) not in (list, tuple):
        raise barrier_flow._Unkeyed
    return tuple((type(m[0]), m[0], type(m[1]), m[1]) + tuple(m[2:]) for m in metas)


def _repair_loop_carried(tbl, texts, preds, metas, ctrls, addrs, caps,
                         constraints=None):
    """Raise-only loop-carried floor pass, parity with verify_kernel: the same bodies
    and edges (loop_walk_bodies, loop_edges).  Raising a slot every path of an edge's
    window runs grows its wrapped spacing 1:1, and the latch slot is in every window, so
    it absorbs first.  Raises are monotone, so the fixpoint ends within len(edges) + 1
    rounds.  A deficit the caps cannot absorb becomes an Infeasibility (rule
    "loop_carried") left to the fail-closed verify gate."""
    from predict_stall import _call_state
    if not addrs:
        return preds   # no address map, no target resolution; verify still fails closed
    _pfl = getattr(tbl, "pair_floors", None)
    pooled = _pfl.full if _pfl is not None else tbl.floors_full
    if not pooled:
        return preds
    a = tbl.arch
    bodies, roles_l, fsl, er, ltok, lnosb, lxu = _loop_texts(a, texts, metas, addrs,
                                                             _pfl is not None)
    if not bodies:
        return preds
    for h, b in bodies:
        tgt = loop_targets(h, b, metas, texts, addrs)
        edges = loop_edges(h, b, metas, texts, ctrls, a, pooled, tgt,
                               roles_l, fsl, er, lnosb,
                               getattr(_pfl, "unsafe", None), chain=_pfl)
        if not edges:
            continue
        live = list(range(len(edges)))
        for _ in range(len(edges) + 1):
            # (`always` depends on the body and its branches only, not the stalls)
            pm, sm, always = loop_min_paths(h, b, preds, metas, texts, addrs, tgt)
            worst = None
            short = []
            for ei in live:
                x, prev, fl, cls, _r, flc, _s = edges[ei]
                sp = sm[prev] + pm[x]
                if sp >= fl:
                    continue
                if flc != fl and ltok is not None and loop_covered(
                        cls, prev, x, h, b, tgt, always, preds, ctrls, ltok,
                        lxu):
                    fl = flc  # a wait covers the window, as in verify
                    if fl is None or sp >= fl:
                        continue
                short.append(ei)
                if worst is None or fl - sp > worst[0]:
                    worst = (fl - sp, ei, fl)
            live = short
            if worst is None:
                break
            deficit, ei, fl = worst
            x, prev, _fl, cls, reg, _flc, esrc = edges[ei]
            # the latch slot first, then outward over the window's always-run rows; a
            # free row past its yield cap is a last stage, and a pinned row never rises
            wrows = loop_window_rows(h, b, tgt, prev, x)
            stages = [(False, False)] + ([(False, True)] if constraints is not None else [])
            deficit, raises = absorb(preds, [j for j in range(h, b + 1) if j in wrows],
                                     deficit, caps, constraints, stages)
            if _call_state().REASONS:
                record_absorbs(raises, "floor:%s-loop" % cls, {
                    "prod": prev, "cons": x, "reg": reg, "dep": cls.upper() + "-LOOP",
                    "floor": fl, "add": 0, "prod_root": metas[prev][3],
                    "cons_root": metas[x][3], "src": esrc + "-loop"},
                    "loop-carried %s on %s #%d->#%d needs wrapped spacing >= %d"
                    % (cls.upper(), reg, prev, x, fl))
            if deficit > 0:
                # exhausted: retire the edge so the fixpoint progresses; verify still
                # sees the residual
                live.remove(ei)
                if constraints is not None:
                    constraints.infeasibilities.append(Infeasibility(
                        rule="loop_carried", i=prev, j=x,
                        floor=fl, achieved=fl - deficit, reg=reg,
                        note="loop-carried %s across the backward edge at "
                             "#%d: the body's free-stall capacity cannot "
                             "reach the wrapped-spacing floor"
                             % (cls.upper(), b)))
    return preds


@functools.cache
def _sb_noop_roots(arch):
    """Roots whose write barrier is a value no-op on ``arch``: the exact tier charges
    their latency even behind a waited barrier."""
    from sass_sched.barriers import sb_noop_roots
    return sb_noop_roots(arch)


@functools.cache
def _fp64_inorder_roots(arch):
    """The in-order fp64 roots whose write barrier covers every earlier D-op [R0020];
    empty on the fixed-latency family."""
    import verify_barriers as _vb
    return (frozenset() if _vb.ARCH_ALIAS.get(arch, arch) in _vb.FP64_FIXED_LAT_ARCHES
            else _vb.FP64_INORDER_ROOTS)


_NOT_A_DEST = frozenset(("RZ", "URZ", "PT", "UPT"))


def setwait_slots(texts, metas, ctrls, arch):
    """Per slot, whether it takes the CONS_SETWAIT floor: the next instruction waits a
    barrier it sets or reads its scoreboarded result (the generator then sets and waits).
    USETMAXREG is S7-exempt."""
    from sass_sched.barriers import sets_write_barrier
    out = [False] * len(texts)
    for i in range(len(texts) - 1):
        if metas[i][3] == "USETMAXREG":
            continue
        wr, rd, wt1 = ctrls[i][2], ctrls[i][3], ctrls[i + 1][4]
        waits = wt1 and ((wr != 7 and (wt1 >> wr) & 1) or (rd != 7 and (wt1 >> rd) & 1))
        out[i] = bool(waits or ((metas[i][1] & metas[i + 1][0]) - _NOT_A_DEST and
                                sets_write_barrier(i, texts[i], metas[i], arch, first_use=i + 1)))
    return out


@functools.cache
def _dep_lowered(cls, arch, pfs, cfs):
    if pfs is None or cfs is None:
        return None
    return silicon_rules.dep_lowered_floor(cls, arch, pfs, cfs)


# The work budget of one repair (repair_schedule's round loop), in rows walked: every row the
# Python walk (full and register-only passes) and the native walk (stallwalk_repair_rows) visit,
# each once, a native round that refuses included. Rows, not seconds, so the same call refuses at
# the same round under any load on one host. The two walks resume from different checkpoints (the
# native walk keeps one every max(64, n/512) rows, Python one every _RESUME_K = 64), so above
# 32,768 rows the same call may walk more rows natively than in Python, and a shadow run counts
# both walks. A caller arms one _Budget per fill with walk_budget(); each repair_schedule call
# inside counts its own rows, so a fill forked into a child counts exactly what it would count
# here. None: no budget (every caller but a patch's fill).
_BUDGET = contextvars.ContextVar("repair_walk_budget", default=None)


class _Budget:
    """One fill's budget as one scope sees it: ``rows`` for each repair call here, ``optional`` for
    each call of an optional attempt, and ``spent``, a one-item list the fill's scopes share that
    holds the first optional attempt's refusal."""
    __slots__ = ("rows", "optional", "spent")

    def __init__(self, rows, optional, spent):
        self.rows, self.optional, self.spent = rows, optional, spent


@contextlib.contextmanager
def walk_budget(rows, optional=None):
    """Each repair_schedule call inside may walk about ``rows`` rows (``optional``, default
    ``rows``, inside optional_attempt), then raises RepairBudgetExceeded; ``rows`` None or 0 lifts
    the budget, an optional attempt's included. The count is checked before each round and each
    Python pass, never after the walk that converges, so a call may end up to one round over its
    budget, and a call that walks exactly its budget completes."""
    tok = _BUDGET.set(_Budget(int(rows), int(optional or rows), [None]) if rows else None)
    try:
        yield
    finally:
        _BUDGET.reset(tok)


def walk_limit():
    """The rows a repair_schedule call may walk here, or None."""
    b = _BUDGET.get()
    return None if b is None else b.rows


def walk_state():
    """What a fill's answer reads of the budget, as plain data for a key: (rows per repair call
    here, rows per call of an optional attempt, whether an optional attempt was stopped), or None.
    A fill answered in a forked child or kept from an earlier call stands for this call only when
    its state was this one."""
    b = _BUDGET.get()
    return None if b is None else (b.rows, b.optional, b.spent[0] is not None)


@contextlib.contextmanager
def optional_attempt(on=True):
    """An optional attempt of the fill (``on``): the seed, a pruned or additive attempt, the
    reference and accept-rule fills, each followed by another attempt. Its repair calls get the
    budget's ``optional`` rows. Its first refusal spends the fill's optional budget, and from then
    on every optional attempt raises at its entry, the one place that reads the spend, so an
    attempt that has started runs as it would with no spend. Without a budget, or ``on`` False,
    nothing changes."""
    b = _BUDGET.get()
    if b is None or not on:
        yield
        return
    if b.spent[0] is not None:
        s = b.spent[0]
        raise RepairBudgetExceeded(s.walked, s.limit, s.rounds, s.facts, unrun=True)
    tok = _BUDGET.set(_Budget(b.optional, b.optional, b.spent))
    try:
        yield
    except RepairBudgetExceeded as e:
        if b.spent[0] is None:
            b.spent[0] = e
        raise
    finally:
        _BUDGET.reset(tok)


class RepairBudgetExceeded(RuntimeError):
    """A repair walked past its budget (walk_budget), or (``unrun``) an optional attempt did not run
    because an earlier one had. ``facts`` says what made the walk dear: rows, back edges by the
    source row's opcode, opaque rows, the pass cap, and whether the repair was the constrained one
    (over the compiler's pinned stalls) or the solve's (over predicted stalls for every row).
    ``code`` is distinct from the round-budget record ``repair_budget``."""

    code = "repair_walk_budget"

    def __init__(self, walked, limit, rounds, facts, unrun=False):
        self.walked, self.limit, self.rounds, self.facts = walked, limit, rounds, facts
        self.unrun = unrun
        back = ", ".join("%s %d" % kv for kv in facts["back_by_root"])
        super().__init__(
            "repair_walk_budget: the stall repair walked %d rows in %d rounds, past its budget of "
            "%d rows, without settling. Its path graph over %d rows has %d backward edges (%s) and "
            "%d opaque rows (rows whose next row may be any row), so each round walks up to %d "
            "passes over the kernel" % (
                walked, rounds, limit, facts["rows"], facts["back"], back or "none",
                facts["opaque"], facts["passes"]))

    def __reduce__(self):  # its own arguments, not the message, rebuild it
        return type(self), (self.walked, self.limit, self.rounds, self.facts, self.unrun)

    def failure(self):
        """This refusal as an optional attempt's failure entry: that attempt failed and the next one
        answers, so it is no raise, and a refusal's record leaves the attempt out
        (sassedit.sched_audit._sched_refusal_record)."""
        return "%s: %s; the next attempt answers" % (self.code, (
            "not run, because an earlier optional attempt of this fill stopped at its walk budget"
            if self.unrun else "this optional attempt stopped at its walk budget: its stall repair "
            "walked %d rows in %d rounds, past %d rows per repair call" % (
                self.walked, self.rounds, self.limit)))


def graph_facts(pe, metas, constrained):
    """What a repair's walk cost follows: the path edges ``pe`` (stall_paths.path_edges)."""
    import collections
    from verify_schedule import path_passes
    by = collections.Counter()
    for s, ds in pe.back.items():
        by[metas[s][3] or "?"] += len(ds)
    return {"rows": len(metas), "back": sum(by.values()),
            "back_by_root": sorted(by.items(), key=lambda kv: (-kv[1], kv[0])),
            "opaque": len(pe.opq), "passes": path_passes(pe), "constrained": bool(constrained)}


def charge_walk(limit, walked, rounds, pe, metas, constrained):
    """Raise RepairBudgetExceeded when ``walked`` rows are past ``limit`` (None: no budget)."""
    if limit is not None and walked > limit:
        raise RepairBudgetExceeded(walked, limit, rounds, graph_facts(pe, metas, constrained))

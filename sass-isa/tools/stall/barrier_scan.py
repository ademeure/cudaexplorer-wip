"""The linear barrier scan (verify_barriers) and the undercoverage check against
a reference schedule."""

import bisect
import collections
import functools
import itertools
import operator
import re

import barrier_flow
import sass_rw
import silicon_rules
from analyze_deps import classify_cached, decode_ctrl, guessed_rw, refine_metas
from rsi_core.sass_text import may_fall_through, may_skip, never_runs as guard_never_runs
from barrier_rules import (
    arch_rule_sets, BOUNDARY_ROOTS, _COVER_HAZ_KINDS, cover_r_set,
    depbar_group_waits, depbar_le, DEPBAR_LE_COVER, depbar_set_waits,
    Ev, FENCE_S_WAITERS, FENCE_TOKENS, _fp64_grp,
    fp64_war_arch, _group_wait_full, GRP, guard_of, guarded_rcover_forms, GUESS_RULE,
    Hazard, HEXRE, indexed_ldc, opcode_tok, _rq, reads_late, s10_depbar, S2_ROOTS,
    _strict_grps, SYNCS_ROOTS, _syncs_token_form,
    token_drained_inline, token_index_allowed, TOKEN_WAITERS, UN_AGE, UNDERCOVER_RULE, UNSB_CAP,
    UNSB_OVERFLOW_HELD_ROOT, UNSB_OVERFLOW_ROOT, UNSB_OVERFLOW_ROOTS, WALK_BREAKS, _wq,
    xu_order_pairs, xu_ordered_forms, _XU_RCOVER,
    _XU_RCOVER_BIT, xu_rcover_coverer)
from barrier_flow import (
    ALL_PRED, _pred_writes, RowPaths, _rw_unsure_sync, UNIFORM_EXIT_ARCHES, ur_war_sources)


def _unsb_push(lst, u, held=None):
    """Bounded append (UNSB_CAP): overflow folds the oldest event into a per-queue union
    summary, since silent eviction was a probe-proven bypass.  The union fails closed:
    regs union, pos/cyc max, guard '' and no sibling.  A read ``held`` names (no measured
    read time, or still younger than every WAR floor) folds into the queue's held summary,
    whose S4 record reads "held"; any other event into the plain one."""
    if len(lst) >= UNSB_CAP:
        old = lst.pop(next(k for k, x in enumerate(lst) if x.root not in UNSB_OVERFLOW_ROOTS))
        want = (UNSB_OVERFLOW_HELD_ROOT if held is not None and old.kind == "R" and held(old)
                else UNSB_OVERFLOW_ROOT)
        summ = next((x for x in lst if x.root == want), None)
        if summ is None:
            summ = Ev(old.kind, -1, old.pos, old.cyc, want, old.grp, (), "")
            lst.insert(0, summ)
        summ.regs = tuple(sorted(set(summ.regs) | set(old.regs)))
        summ.pos = max(summ.pos, old.pos)
        summ.cyc = max(summ.cyc, old.cyc)
        summ.xcu = old.xcu  # the newest folded read: a retire after it marked it
    lst.append(u)


class _Scan:
    """One verify call: the kernel's rows and words and the arch's rule sets, read alike
    by the linear scan and the cfg walk (verify_barriers._touch, _cfg_walk)."""
    __slots__ = ("texts", "metas", "stalls", "wrtdb", "readb", "watdb", "arch", "strict",
                 "war_floors", "canon", "vl_w", "s3_roots", "s4_unsb", "floors_na",
                 "fp64_war", "welide", "cover_r_ok", "grps", "xu_rw", "xu_bit", "grcov", "xo",
                 "dle", "uexit")

    def __init__(self, texts, metas, stalls, wrtdb, readb, watdb, arch, strict, war_floors):
        self.texts, self.metas, self.stalls = texts, metas, stalls
        self.wrtdb, self.readb, self.watdb = wrtdb, readb, watdb
        self.arch, self.strict, self.war_floors = arch, strict, war_floors
        canon, self.vl_w, self.s3_roots, self.s4_unsb, self.floors_na = arch_rule_sets(arch)
        self.canon = canon
        self.fp64_war = fp64_war_arch(canon)   # F64-form converts join S4 (text-gated)
        self.welide = silicon_rules.war_elision_table(canon)
        self.cover_r_ok = cover_r_set(canon)   # + fp64_rq on FP64_RCOVER_ARCHES
        roots = [m[3] for m in metas]
        grps = (_strict_grps(texts, roots, canon) if strict
                else [GRP.get(rt, rt) for rt in roots])
        fg = _fp64_grp(canon)
        self.grps = grps if fg == "fp64" else [fg if g == "fp64" else g for g in grps]
        self.xu_rw = strict and _XU_RCOVER in self.cover_r_ok   # XU_RCOVER_ARCHES
        self.xu_bit = _XU_RCOVER_BIT in self.cover_r_ok         # XU_RCOVER_BIT_ONLY
        self.grcov = guarded_rcover_forms(canon) if strict else frozenset()
        self.xo = xu_order_pairs(canon) if strict else {}
        self.dle = canon in DEPBAR_LE_COVER   # a full DEPBAR.LE covers like a bit
        self.uexit = canon in UNIFORM_EXIT_ARCHES     # drain URs at EXIT


def verify_barriers(texts, his, stalls=None, ylds=None, wrtdb=None,
                    readb=None, watdb=None, arch="", war_floors=False,
                    info=True, addrs=None, strict_bb=False, cfg=False,
                    strict=False, calls=None):
    """Verify one kernel's barrier schedule against spec rules S0-S10 (+ X1/X2/X3
    advisories).  Returns list[Hazard]; blocking records have sev == 'HAZ'.

    The schedule fields default to decoding ``his``.  war_floors enables the S4 distance
    whitelist (calibration only); info=False drops INFO records; strict_bb keeps
    cross-block hazards blocking, as generated schedules need.  strict=True is the
    generated / foreign / partial-fill mode (width-split XU cover, B2's guarded read
    setters; off for auditing NVIDIA, whose idioms these are).  cfg=True replaces the
    event verdicts with the path-exact CFG walk; S2/S3/S5/S6 stay linear.  ``calls``: a
    dict the cfg walk fills with the producers pending at each X3 'call-unresolved'
    (``_cfg_walk``).

    Kept for the scope (``barrier_flow.kept``) when ``calls`` is None: the fill gate's last
    scan, the waiver's and restore_reference_waits' scans of the same words were three walks
    of one program. The key holds every argument, the R/W classifier in force, the guess
    opt-in, the context's landings and traps, and the branch bounds the cfg walk credits
    (``cfg_edge_bounds``: a reloaded timing law keys apart); ``kept`` adds the world and the
    environment.
    """
    if calls is not None:
        return _verify_barriers(texts, his, stalls, ylds, wrtdb, readb, watdb, arch, war_floors,
                                info, addrs, strict_bb, cfg, strict, calls)
    def key():
        # read only inside a scope: a scan outside one imports nothing more
        import verify_barriers as _vb
        from sass_sched import cfg as _scfg
        seq = barrier_flow._seq
        return ("verify_barriers", seq(texts), None if his is None else seq(his),
                *(None if f is None else seq(f) for f in (stalls, ylds, wrtdb, readb, watdb)),
                arch, war_floors, info, None if addrs is None else seq(addrs), strict_bb, cfg,
                strict, sass_rw.guess_allowed(), _scfg.context_key(),
                _vb.cfg_edge_bounds(arch))
    return barrier_flow.kept(
        key, lambda: _verify_barriers(texts, his, stalls, ylds, wrtdb, readb, watdb, arch,
                                      war_floors, info, addrs, strict_bb, cfg, strict, None),
        list)


def _verify_barriers(texts, his, stalls, ylds, wrtdb, readb, watdb, arch, war_floors, info,
                     addrs, strict_bb, cfg, strict, calls):
    from verify_barriers import (
        _cfg_walk, _completes_after, _cover_w_ok, _exit_uniform,
        f64_convert_war, gdj, guard_rewritten, held_reader, mark_rewritten, _push_read, rcls,
        WAR_FLOOR_CROSS,
        _depbar, _shared_store_sync, _sts_hold, syncs_phase_read, _touch,
        _Touchable, _touch_unsb, _waits, _xu_rcovered)
    _rw_unsure_sync()
    n = len(texts)
    if any(f is None for f in (stalls, wrtdb, readb, watdb)):
        dec = [decode_ctrl(h) for h in his]
        stalls, wrtdb, readb, watdb = (
            f if f is not None else [d[k] for d in dec]
            for f, k in ((stalls, 0), (wrtdb, 2), (readb, 3), (watdb, 4)))
    # The generator runs on refine_metas' view, so the verifier must too.  A guessed row
    # becomes the blocking S0 record below rather than raising.
    metas = refine_metas(texts, [classify_cached(t, allow_guess=True)
                                 for t in texts])
    sc = _Scan(texts, metas, stalls, wrtdb, readb, watdb, arch, strict, war_floors)
    canon, fp64_war, grps, grcov = sc.canon, sc.fp64_war, sc.grps, sc.grcov

    # A flow break does not end the S6 / S10 reasoning: their walks read the rows'
    # control as RowPaths draws it (a branch target is a hex literal against real addrs,
    # else the 16-byte grid).
    paths = RowPaths(texts, metas, addrs)
    row_of, grid, brk, follow = paths.row_of, paths.grid, paths.brk, paths.follow
    mark = [False] * n      # block leaders and boundary rows
    for i, t in enumerate(texts):
        root = metas[i][3]
        if root in BOUNDARY_ROOTS or root == "BSSY":
            mark[i] = mark[i] or root != "BSSY"
            for hx in HEXRE.findall(t):
                j = row_of(int(hx, 16))
                if j is not None:
                    mark[j] = True
    bpre = list(itertools.accumulate(mark, initial=0))

    def bb(a, b):  # any block boundary strictly inside (a, b); strict_bb never downgrades
        return not strict_bb and (b <= a or bpre[b] > bpre[a + 1])

    @functools.cache
    def cograph():
        from sass_sched.cfg import build_cfg, unknown_transfers
        g = build_cfg(texts, grid, metas)
        u = unknown_transfers(texts, grid, metas, cfg=g)
        return g, bool(u.rows or u.calls or u.unproven), {}

    def runs_between(i):
        """For a counted DEPBAR at row ``i``: whether every path from ``e.pos`` to ``i``
        runs ``f.pos``.  An unseen transfer counts no setter; a path the graph
        cannot follow (CALL, RET, a dead end) refuses."""
        g, anywhere, memo = cograph()
        if anywhere or not g.blocks:
            return lambda e, f: False
        bi = g.block_of[i]

        def opaque(lo, hi):
            # build_cfg has no return edges, so a callee or RET may hide a path
            return any(metas[k][3].startswith(("CALL", "RET"))
                       for k in range(lo, hi))

        def dead_end(b):
            # an EXIT, or a trap build_cfg proves never returns (CFG.md "Traps": a BPT
            # with no successor above the last row), ends a path
            e = g.blocks[b][1]
            return not g.succ.get(b) and metas[e - 1][3] != "EXIT" and not (
                metas[e - 1][3] == "BPT" and e < len(metas))

        def avoids(e, f):
            be, bf = g.block_of[e.pos], g.block_of[f.pos]
            if be == bf and e.pos < f.pos:
                return opaque(e.pos + 1, f.pos)   # f follows e in its block
            # straight from e to i with no f, or e's own block hides a path
            if (be == bi and e.pos < i) or opaque(e.pos + 1, g.blocks[be][1]) or dead_end(be):
                return True
            todo = [s for s, _k in g.succ.get(be, ())]
            seen = set()
            while todo:
                b = todo.pop()
                if b in seen:
                    continue
                seen.add(b)
                if b == bf:
                    if opaque(g.blocks[bf][0], f.pos):
                        return True
                    continue
                if b == bi or opaque(*g.blocks[b]) or dead_end(b):
                    return True
                todo.extend(s for s, _k in g.succ.get(b, ()))
            return False

        def check(e, f):
            key = (e.pos, f.pos, i)
            if key not in memo:
                memo[key] = not avoids(e, f)
            return memo[key]
        return check

    haz = []
    dep_waits = depbar_group_waits(texts)
    dep_sets = depbar_set_waits(texts)
    roots = [m[3] for m in metas]
    # each completion token row's index (a drain on an index another token rides
    # may be this one's group wait)
    tok_at = {k: (wrtdb[k] if roots[k] == "LDGDEPBAR" else readb[k]) for k in range(n)
              if roots[k] in ("LDGDEPBAR", "UTMACMDFLUSH")}
    s10 = (silicon_rules.issue_floors(canon, "DEPBAR")
           if "DEPBAR" in silicon_rules.issue_floor_producers(canon) else None)
    s10_last = None

    def emit(rule, kind, i, j, reg, bar, sp, blocking, note=""):
        if blocking or info:
            haz.append(Hazard(rule, kind, i, j, reg, bar, sp, "HAZ" if blocking else "INFO", note))

    # The S6 token scans: the first consumer on a path ends that path, and each consumer
    # met gives its own record, so one an edit adds on another path is reported.
    _s6_miss = set()

    def _s6_hit(i, j, w, tok, kind, rj, at):
        via = "" if at is None else " (across the branch at %d)" % at
        if w != 7:
            emit("S6", kind, i, j, "", w, 0, True,
                 "%s token SB%d not waited by the %s at %d%s" % (tok, w, rj, j, via))
        elif j not in _s6_miss:
            _s6_miss.add(j)
            emit("S6", "missing-wrtdb", i, j, "", -1, 0, True,
                 "%s sets no token; the %s at %d needs it%s" % (tok, rj, j, via))

    def _s6_scan(i, w, tok, step, st, at_branch):
        _s6_miss.clear()
        for j in range(i + 1, n):
            st, stop = step(j, st)
            if stop:
                break
            if brk(j):
                # Follow every successor path; refuse an unresolved one
                if (lost := follow(j, at_branch(j, st), step)) is not None:
                    where = "%s at %d%s" % (metas[j][3], j, lost)
                    if w != 7:
                        emit("S6", "token-unresolved", i, j, "", w, 0, True,
                             "%s token SB%d outstanding at an unresolved "
                             "flow break %s" % (tok, w, where))
                    else:
                        emit("S6", "missing-wrtdb", i, j, "", -1, 0, True,
                             "%s sets no token, and a consumer may follow "
                             "the unresolved flow break %s" % (tok, where))
                break

    # S0: a row with guessed R/W sets has no dependency model (RW_SYNTH.md); INFO only
    # under SASS_RW_ALLOW_GUESS=1
    for gi, gopc, gt in guessed_rw(texts):
        emit(GUESS_RULE, "guessed-rw", gi, gi, "", 7, 0,
             blocking=not sass_rw.guess_allowed(),
             note=f"{gopc}: register R/W sets are a GUESS (no rule, no "
                  f"rw_synth spec, no learned entry) -- {gt}")

    pend = [[] for _ in range(6)]   # one counter per index, both kinds
    ever = 0  # bit b: index b was ever set
    unsb_w = collections.defaultdict(list)  # w-queue -> [Ev]
    unsb_r = collections.defaultdict(list)  # r-queue -> [Ev]
    cyc = 0
    live = _Touchable(pend, lambda e: (e.b, e.pos, e.kind == "W"))  # pend lists: row order
    holds = [[], [], []]  # _shared_store_sync's STS reads

    marked = {}  # cover key -> the newest event position its retires marked behind
    pos = operator.attrgetter("pos")

    def older(key, e):
        """The pending events older than e that no earlier retire under ``key`` marked: rows
        append (a read just before its own write), so each pend list is in row order, and an
        older event pending now was pending, and marked, at that retire."""
        lo = marked.get(key, -1)
        marked[key] = max(lo, e.pos)
        return [x for lst in pend if lst for x in
                lst[bisect.bisect_left(lst, lo, key=pos):bisect.bisect_left(lst, e.pos, key=pos)]]

    def retire(e, i, full=True, bit=False, le=False):
        """Retire ``e`` at row i, marking the earlier pending events it covers."""
        e.waited = True
        live.drop(e)
        if e.kind == "W" and e.sib is not None:
            e.sib.sibw = True  # own wrtdb waited => the sibling read's operands were read
        if le and not full:
            # A counted drain proves this event but moves no shared cover; it
            # covers only an earlier unscoreboarded write of an admitted order that
            # every path from it to the DEPBAR runs this setter after
            if e.kind == "W" and not guard_never_runs(e.guard):
                wq = _wq(e.grp)
                if unsb_w.get(wq):
                    rb = runs_between(i)
                    # never an overflow summary: co-execution is unproven
                    unsb_w[wq] = [u for u in unsb_w[wq]
                                  if u.pos > e.pos
                                  or u.root in UNSB_OVERFLOW_ROOTS
                                  or not _completes_after(e, u, canon)
                                  or not rb(u, e)]
            return
        # A predicated-off setter still arms and releases its write barrier in
        # queue order; the read side keeps B2 outside GUARDED_RCOVER_FORMS.
        g_r = (full and bit and e.kind == "R"
               and not guard_never_runs(e.guard)
               and opcode_tok(texts[e.pos]) in grcov)
        if strict and e.guard and not (g_r or (
                e.kind == "W" and not guard_never_runs(e.guard))):
            return
        rq = _rq(e.grp)
        if e.kind == "W":
            wq = _wq(e.grp)
            if _cover_w_ok(wq):
                for x in older(("W", wq), e):
                    if x.kind == "W" and _wq(x.grp) == wq:
                        x.cov = True
                if unsb_w.get(wq):
                    unsb_w[wq] = [u for u in unsb_w[wq] if u.pos > e.pos]
            if strict and full and e.grp == "xu" and (bit or not sc.xu_bit or (le and sc.dle)):
                # Any narrow-XU coverer, admitted or not: a read behind an unadmitted one
                # is noted ``xucov-unproven`` (the words carry the cover, silicon has not
                # measured it).
                cover = sc.xu_rw and xu_rcover_coverer(canon, texts[e.pos])
                for x in older(("X", bool(cover)), e) + [
                        u for q in unsb_r.values() for u in q if u.pos < e.pos]:
                    if x.kind == "R":
                        x.xcu = True
                        if cover and _xu_rcovered(
                                fp64_war, x.grp, x.root, texts[x.pos], canon):
                            x.cov = True
                if cover and unsb_r.get(rq):
                    unsb_r[rq] = [u for u in unsb_r[rq] if u.pos > e.pos or not _xu_rcovered(
                        fp64_war, u.grp, u.root, texts[u.pos], canon)]
        if strict and e.guard and not g_r:
            return  # guarded_cover_grps: write cover only, as the cfg walk
        if rq in sc.cover_r_ok:
            # B2: a guarded setter covers only the GUARDED_RCOVER_FORMS reads
            forms = grcov if strict and e.guard else None
            for x in older(("R", rq, forms is None), e):
                if x.kind == "R" and _rq(x.grp) == rq \
                        and (forms is None or opcode_tok(texts[x.pos]) in forms):
                    x.cov = True
            if unsb_r.get(rq):
                unsb_r[rq] = [u for u in unsb_r[rq] if u.pos > e.pos or (
                    forms is not None and opcode_tok(texts[u.pos]) not in forms)]

    for i in range(n):
        t = texts[i]
        reads, writes, sig, root, isbar = metas[i]
        w, r, wat = wrtdb[i], readb[i], watdb[i]
        g2 = guard_of(t)

        if w != 7 and root in S2_ROOTS:
            emit("S2", "alloc-destless", i, -1, "", w, 0, True, root)
        if (w != 7 or r != 7) and root in sc.s3_roots:
            emit("S3", "alloc-fixedlat", i, -1, "",
                 w if w != 7 else r, 0, True, root)
        if r != 7 and root == "BMOV" and not any(re.fullmatch(r"R\d+", x) for x in reads):

            emit("S3", "alloc-uc-readb", i, -1, "", r, 0, True,
                 "%s reads no R: a readb is an illegal encoding" % root)
        if r == 7 and reads_late(root, t):
            emit("S5", "missing-readb", i, -1, "", -1, 0, True, root)
        if root == "DEPBAR" and may_skip(t):
            # Under a false guard a DEPBAR waits nothing, but the scans read it as
            # executed.  No compiler emits one (0 in 35 M rows).
            emit("S6", "guarded-depbar", i, -1, "", -1, 0, True, root)
        ftok = opcode_tok(t).rstrip(";") if root == "FENCE" else ""
        if w == 7 and root == "LDGDEPBAR":
            emit("S6", "missing-wrtdb", i, -1, "", -1, 0, True, root)
        if ftok in FENCE_TOKENS:





            at_bar = ftok.endswith(".S")
            waiters = FENCE_S_WAITERS if at_bar else TOKEN_WAITERS

            def s6_step(j, st, i=i, w=w, ftok=ftok, at_bar=at_bar, g2=g2,
                        waiters=waiters):
                # st = (the branch row a path crossed or None, guard rewritten)
                if w != 7:
                    if (watdb[j] >> w) & 1:
                        return st, True
                    if depbar_le(texts[j]) == (w, 0):
                        return st, True
                rj = metas[j][3]
                at, dirty = st
                if rj in waiters:
                    tdj = gdj(g2, guard_of(texts[j]))
                    if dirty or not tdj:
                        _s6_hit(i, j, w, ftok, "token-not-waited", rj, at)
                        if not tdj:
                            return st, True
                        # keeps_live: it may not have run on every lane
                if rj == "BAR" and at_bar:
                    _s6_hit(i, j, w, ftok, "token-past-bar", "BAR", at)
                    return st, True
                # a CALL's callee may write any predicate (fail closed)
                if not dirty and g2 and (rj == "CALL" or guard_rewritten(
                        g2, _pred_writes(texts[j], metas[j][1]))):
                    return (at, True), False
                return st, False

            _s6_scan(i, w, ftok, s6_step,
                     (None, guard_rewritten(g2, _pred_writes(t, writes))),
                     lambda j, st: (j, st[1]))
        if root in SYNCS_ROOTS and not writes and _syncs_token_form(t):
            stok = opcode_tok(t)

            def s6s_step(j, st, i=i, w=w, tok=stok):
                if w != 7 and (watdb[j] >> w) & 1:
                    return st, True
                if metas[j][3] != "BAR":
                    return st, False
                _s6_hit(i, j, w, tok, "token-past-bar", "BAR", st)
                return st, True

            _s6_scan(i, w, stok, s6s_step, None, lambda j, st: j)
        # The group wait names its index: a token elsewhere is never waited.  Law Z3: the
        # bulk group wait drains the FLUSH's readb by index (7 / 7).
        tok = {"LDGDEPBAR": (w, "sets"), "UTMACMDFLUSH": (r, "readb")}.get(root)
        # A bare DEPBAR {..} the token meets first holds it too.
        if tok and tok[0] != 7 and (dep_waits or dep_sets):
            want, why = token_index_allowed(
                texts, i, dep_waits, dep_sets, roots, follow=follow,
                others=frozenset(b for k, b in tok_at.items() if k != i and b != 7))
            if tok[0] not in want and not (
                    (not dep_waits or _group_wait_full(texts, i, dep_waits))
                    and token_drained_inline(texts, metas, watdb, i, tok[0], brk=brk)):
                emit("S6", "token-index", i, -1, "", tok[0], 0, True,
                     "%s %s SB%d but %s" % (root, tok[1], tok[0], why))

        if wat:
            _waits(pend, ever, i, wat, lambda e, c=cyc: c - e.cyc, lambda e, i=i: bb(e.pos, i),
                   lambda e, i=i: retire(e, i, bit=True), emit)
        if root == "DEPBAR" and not may_skip(t):
            _depbar(pend, t, canon, lambda e, i=i, **kw: retire(e, i, **kw),
                    lambda i=i: runs_between(i))

        if sc.uexit and root == "EXIT":
            # A write set across a block boundary is only INFO here
            _exit_uniform(
                pend, [u for lst in unsb_w.values() for u in lst], i, emit,
                lambda e: _cover_w_ok(_wq(e.grp)) and e.cov,
                lambda e, c=cyc: c - e.cyc, lambda e, i=i: not bb(e.pos, i))

        if root == "BAR":
            _shared_store_sync(t, root, holds, list(unsb_r.values()),
                               lambda pos, i=i: bpre[i] == bpre[pos + 1],
                               canon=canon, stall=stalls[i])

        if reads or writes:
            rd, wr = set(reads), set(writes)
            rdwr = rd | wr
            for e in live.hits(rdwr, wr):  # a read event is touched only by a write (S4)
                _touch(sc, e, i, root, g2, rd, wr, cyc - e.cyc, bb(e.pos, i), emit)
            # a toucher kills an unscoreboarded event whether it flags or not
            for un in (unsb_w, unsb_r):
                for q, lst in un.items():
                    if lst:
                        un[q] = [u for u in lst
                                 if (rdwr if u.kind == "W" else wr).isdisjoint(u.regs) or _touch_unsb(
                                     sc, u, i, root, g2, rd, wr, cyc - u.cyc, bb(u.pos, i), emit)]

        # XU issue order: an orderer issues only after every earlier XU op of a form it
        # orders collected its sources.  Linear: its own straight line only; an overflow
        # summary stays (fail closed).
        xrd = xu_ordered_forms(t, sc.xo) if sc.xo else ()
        if xrd:
            for q in unsb_r:
                if unsb_r[q]:
                    unsb_r[q] = [u for u in unsb_r[q]
                                 if u.root in UNSB_OVERFLOW_ROOTS
                                 or bpre[i] != bpre[u.pos + 1]
                                 or opcode_tok(texts[u.pos]) not in xrd]

        # S8: this word's own sets come after its waits.  X1: a set on an index with an
        # event pending (a read sharing the write's index is the write's own pair).
        for b in (w,) if r == w else (w, r):
            if b != 7 and pend[b]:
                lastv = pend[b][-1]
                emit("X1", "reset-live", i, lastv.pos, "", b, cyc - lastv.cyc, False, root)
        ev_w = None
        if w != 7:
            ev_w = Ev("W", w, i, cyc, root, grps[i],
                      tuple(writes), g2)
            pend[w].append(ev_w)
            live.add(ev_w)
            ever |= 1 << w
        if r != 7:
            rregs = (tuple(x for x in reads if rcls(x) == "R")  # mask scope
                     + ur_war_sources(root, t, reads))
            ev_r = Ev("R", r, i, cyc, root, grps[i], rregs, g2)
            if ev_w is not None:
                ev_r.sib = ev_w
                ev_w.sib = ev_r
            _push_read(pend[r], ev_r, r == w)
            live.add(ev_r)
            _sts_hold(holds, ev_r)
            ever |= 1 << r
        if root in sc.vl_w and writes and w == 7:
            u = Ev("W", -1, i, cyc, root, grps[i],
                   tuple(writes), g2)
            _unsb_push(unsb_w[_wq(u.grp)], u)
        if (root in sc.s4_unsb or (fp64_war and f64_convert_war(root, t))
                or indexed_ldc(root, t) or syncs_phase_read(root, t, w)) \
                and r == 7:
            rregs = (tuple(x for x in reads if rcls(x) == "R")
                     + ur_war_sources(root, t, reads))
            if rregs:
                u = Ev("R", -1, i, cyc, root, grps[i], rregs, g2)
                u.sib = ev_w
                ql = unsb_r[_rq(u.grp)]
                if root in SYNCS_ROOTS:
                    # Drop a PHASECHK read whose completion was waited before
                    # the cap folds it
                    ql[:] = [x for x in ql if not (
                        x.root in SYNCS_ROOTS and x.sib is not None
                        and x.sib.waited)]
                _unsb_push(ql, u, held=lambda e: u.cyc - e.cyc < WAR_FLOOR_CROSS or held_reader(
                    fp64_war, e.root, texts[e.pos], wrtdb[e.pos]))
                _sts_hold(holds, u)

        # Once a row may rewrite a guard's predicate, no pending event uses that
        # guard for disjointness.  A CALL counts as a writer.
        pw = ALL_PRED if root == "CALL" else _pred_writes(t, writes)
        if pw:
            mark_rewritten([*pend, *unsb_w.values(), *unsb_r.values()], pw)

        if s10 is not None:
            if root == "DEPBAR" and s10_depbar(t):
                s10_last = (i, cyc)
            elif s10_last is not None:
                sp10 = cyc - s10_last[1]
                bf10 = s10.floor_for(root)
                if bf10 and sp10 < bf10:
                    emit("S10", "depbar-shared-read", i, s10_last[0], "", 7, sp10,
                         not bb(s10_last[0], i),
                         "%s %d cycles after DEPBAR.LE, floor %d" % (root, sp10, bf10))
                if sp10 >= s10.max:
                    s10_last = None
        if root in WALK_BREAKS or (s10_last is not None and brk(i)):
            # A conditional break, CALL, BREAK, .DIV / .CONV branch and
            # every scan_transfers row keep the linear state for their
            # fall-through, so they matter here only while an S10 floor is pending.
            brk_cond = (root not in WALK_BREAKS or root in ("CALL", "BREAK")
                        or may_fall_through(t, root))
            if s10 is not None and s10_last is not None:
                # The DEPBAR floor binds on every successor path
                dep_i, dep_c = s10_last
                c0 = cyc + stalls[i] - dep_c

                def s10_step(j, c, dep_i=dep_i, brk=i):
                    if c >= s10.max:
                        return c, True
                    rj = metas[j][3]
                    bf = s10.floor_for(rj)
                    if bf and c < bf:
                        emit("S10", "depbar-shared-read", j, dep_i, "", 7, c,
                             True, "%s %d cycles after DEPBAR.LE (across the "
                             "branch at %d), floor %d" % (rj, c, brk, bf))
                        return c, True
                    if rj == "DEPBAR" and s10_depbar(texts[j]):
                        return c, True   # its own linear state, in the row loop
                    # a row whose own stall ends the window ends the path
                    c += stalls[j]
                    return c, c >= s10.max

                if c0 < s10.max and (lost := follow(
                        i, c0, s10_step, skip=(i + 1 if brk_cond else None))) is not None:
                    emit("S10", "depbar-unresolved", i, dep_i, "", 7, c0, True,
                         "DEPBAR.LE floor still binding at an unresolved "
                         "flow break %s at %d%s" % (root, i, lost))
            if not brk_cond:
                unsb_w.clear()
                unsb_r.clear()
                s10_last = None
        cyc += stalls[i]
        if (i & 63) == 0:  # age out stale unsb entries (bar_scan policy)
            for un in (unsb_w, unsb_r):
                for q, lst in un.items():
                    if lst and i - lst[0].pos > UN_AGE:
                        un[q] = [u for u in lst if i - u.pos <= UN_AGE]
    if not cfg or n == 0:
        return haz
    # cfg mode: the walk re-derives the event verdicts; keep the allocation rules only
    keep = [h for h in haz
            if not (h.rule in ("S7", "X1", "X2")
                    or (h.rule == "S1" and h.kind in
                        ("raw", "waw", "raw-nosb", "waw-nosb",
                         "exit-uniform", "exit-uniform-nosb"))
                    or (h.rule == "S4" and h.kind in
                        ("war", "war-nosb")))]
    return keep + _cfg_walk(sc, info, addrs, his=his, ylds=ylds, calls=calls)


def blocking(hazards):
    return [h for h in hazards if h.sev == "HAZ"]


def _cover_dep_keys(hazards):
    """{(base kind, i, j, reg): first Hazard} over the deps ``hazards`` flags as not
    covered; scoreboarded vs -nosb normalized away."""
    keys = {}
    for h in blocking(hazards):
        base = _COVER_HAZ_KINDS.get(h.kind) if h.rule in ("S1", "S4") else None
        if base is not None:
            keys.setdefault((base, h.i, h.j, h.reg), h)
    return keys


def undercoverage_vs_reference(texts, ref_his, gen_his, *, arch="",
                               ref_fields=None, gen_fields=None,
                               addrs=None, war_floors=True, cfg=False):
    """B4 (FIX_PLAN.md): the generated schedule's barrier coverage must be a superset of
    the NVIDIA reference's.  Returns a U1 'undercover-<base>' Hazard per dependency the
    generated schedule leaves uncovered and the reference covers, the one direction that
    can under-stall a real GPU.  Pass ref_his / gen_his, or ref_fields / gen_fields =
    (stalls, wrtdb, readb, watdb)."""
    def _haz(his, fields):
        st, w, r, wat = fields if fields is not None else (None,) * 4
        return verify_barriers(texts, his, stalls=st, wrtdb=w, readb=r,
                               watdb=wat, arch=arch, war_floors=war_floors,
                               info=False, addrs=addrs, cfg=cfg)

    ref = _cover_dep_keys(_haz(ref_his, ref_fields))
    gen = _cover_dep_keys(_haz(gen_his, gen_fields))
    out = []
    for base, i, j, reg in sorted(gen.keys() - ref.keys()):
        src = gen[base, i, j, reg]
        out.append(Hazard(UNDERCOVER_RULE, "undercover-" + base, i, j, reg, src.bar, src.spacing,
                          "HAZ", "gen<ref coverage; gen=%s %s" % (src.rule, src.kind)))
    return out

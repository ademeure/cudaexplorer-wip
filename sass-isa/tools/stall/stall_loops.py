"""Loop bodies the verify walk re-enters, and the windows that cross a back edge."""

import bisect
import itertools
import os

from analyze_deps import BRANCH_TGT_RE, kind_of as _kind, war_reads
import unsafe_rows as _unsafe_rows
from mine_floors_strict import guard_only_reg, guard_reg_of, low_reg
from stall_rows import BRANCHES, guard_may_skip, _never_runs, write_count, XU_ORDER_TRIES
from stall_floors import (
    async_read_rows, _dep_floor, earlier_reader_rows, earlier_war_cap, earlier_war_floor,
    _raw_floor)
from stall_laws import raise_to, sb_law_pdest, sb_raw_law, sb_waw_law

# direct-branch roots admissible as inner forward edges under LOOP_INNER
INNER_DIRECT = ("BRA", "JMP")


def loop_inner_enabled():
    """The LOOP_INNER flag, read here by verify and repair so they flip together (one
    side alone flags what the other cannot fix)."""
    return os.environ.get("LOOP_INNER") == "1"


def iter_loop_bodies(metas, texts, addrs, max_body=400,
                     allow_inner_within=False, inner_forward=False):
    """Yield ``(h, b)`` for every single-block backward-edge loop: a branch at ``b`` to
    an earlier ``h``, at most ``max_body`` rows, with no CALL/RET/EXIT/BAR/BSYNC/WARPSYNC
    and no inner branch.  ``allow_inner_within`` (lc_verify) admits inner branches that
    stay inside or do not resolve; ``inner_forward`` (LOOP_INNER) admits direct forward
    in-body branches under a direct latch.  The one detector repair and verification
    share."""
    a2i = {ad: i for i, ad in enumerate(addrs)}
    for b in range(len(metas)):
        if metas[b][3] not in BRANCHES:
            continue
        m = BRANCH_TGT_RE.search(texts[b])
        if not m:
            continue
        h = a2i.get(int(m.group(1), 16))
        if h is None or h >= b or (b - h) > max_body:
            continue
        latch_direct = metas[b][3] in INNER_DIRECT
        for x in range(h, b + 1):
            rt = metas[x][3]
            if rt in ("CALL", "RET", "EXIT", "BAR", "BSYNC", "WARPSYNC"):
                break
            if rt not in BRANCHES or x == b:
                continue
            mm = BRANCH_TGT_RE.search(texts[x])
            tgt = a2i.get(int(mm.group(1), 16)) if mm else None
            if inner_forward and latch_direct:
                if rt not in INNER_DIRECT or tgt is None or not x < tgt <= b:
                    break
            elif not allow_inner_within or (mm and (tgt is None or not h <= tgt <= b)):
                break
        else:
            yield h, b


def loop_walk_bodies(metas, texts, addrs):
    """The loop bodies the loop-carried walk takes under the current LOOP_INNER: the one
    list verify, repair, fast.constraints and path_edges read.  The straight-line walks
    carry every other loop, so a drifted copy would leave a loop to neither."""
    if addrs is None:
        return []
    return list(iter_loop_bodies(metas, texts, addrs,
                                 inner_forward=loop_inner_enabled()))


def loop_targets(h, b, metas, texts, addrs):
    """``{row: target}`` for the direct forward in-body branches of ``[h, b]``."""
    a2i = {ad: i for i, ad in enumerate(addrs)}
    tgt_of = {}
    for j in range(h, b):
        if metas[j][3] in INNER_DIRECT:
            m = BRANCH_TGT_RE.search(texts[j])
            if m:
                t = a2i.get(int(m.group(1), 16))
                if t is not None and j < t <= b:
                    tgt_of[j] = t
    return tgt_of


def loop_min_paths(h, b, stalls, metas, texts, addrs, tgt_of=None):
    """Min-path DPs for a LOOP_INNER body ``[h, b]``: ``(prefix_min, suffix_min,
    always)``.  Both branch outcomes count as feasible (predication is not tracked), so
    the minimum ranges over a superset: sound to accept against.  An inner-branch-free
    body degenerates to the classic linear math (tests/test_loop_inner.py)."""
    if tgt_of is None:
        tgt_of = loop_targets(h, b, metas, texts, addrs)
    inf = float("inf")
    prefix_min = {j: inf for j in range(h, b + 1)}
    prefix_min[h] = 0
    for j in range(h, b):        # index order is topological (forward DAG)
        c = prefix_min[j] + stalls[j]
        if c < prefix_min[j + 1]:
            prefix_min[j + 1] = c
        t = tgt_of.get(j)
        if t is not None and c < prefix_min[t]:
            prefix_min[t] = c
    suffix_min = {b: stalls[b]}
    for j in range(b - 1, h - 1, -1):
        best = suffix_min[j + 1]
        t = tgt_of.get(j)
        if t is not None and suffix_min[t] < best:
            best = suffix_min[t]
        suffix_min[j] = stalls[j] + best
    always = set(range(h, b + 1))
    for j, t in tgt_of.items():
        always.difference_update(range(j + 1, t))
    return prefix_min, suffix_min, always


def _wrap_walk(h, b, tgt_of, p, block, seen=(), soft=()):
    """The walks of a body ``[h, b]`` from row p over its DAG and back edges into later
    iterations, stopping at a row of ``block`` or at p again (a later run of p stands in
    for this one).  Returns ``{row: {(flag, wraps)}}`` past the back edge."""
    got = {}
    todo = [(h, 1, 0)] if p == b else [(p + 1, 0, 0)]
    t = tgt_of.get(p)
    if t is not None:
        todo.append((t, 0, 0))
    done = set()
    while todo:
        st = todo.pop()
        if st in done:
            continue
        done.add(st)
        j, w, s = st
        if w:
            got.setdefault(j, set()).add((s, w))
        if j == p or j in block or (j in soft and (s or not w)):
            continue
        if j in seen:
            s = 1
        todo.append((h, 2 if w else 1, s) if j == b else (j + 1, w, s))
        t = tgt_of.get(j)
        if t is not None:
            todo.append((t, w, s))
    return got


def loop_edges(h, b, metas, texts, ctrls, arch, pooled, tgt_of=None,
               roles=None, fsigs=None, er=None, nosb=None, unsafe=None, chain=None, charge=None):
    """The loop-carried edges of the body ``[h, b]``, the one enumerator for verify and
    repair: ``[(x, prev, fl, cls, reg, flc, src)]``, ``fl`` / ``flc`` the floors of a
    clean / covered window and ``src`` "pooled", "law" or "earlier".  ``nosb``: rows whose
    write barrier is a value no-op, floored anyway.  ``chain``: the walks'
    PairFloors; a RAW edge also takes its RAW stack, and a WAW or WAR
    edge its dep floor, each asked as the straight-line walks ask it.

    A RAW / WAW window crosses when a walk from ``prev`` to x runs no unguarded write of
    the register.  A WAR reader binds unless an unguarded write orders
    it; the latest reader takes the pooled floor, an earlier one only a physical floor,
    since the mined tiers were mined against the latest reader.  Row x itself is a
    producer of the previous iteration: ``FFMA R4, .., R4`` carries x -> x.  A WAR on a
    register its reader reads asynchronously (stall_floors.async_read_rows) takes at least
    the pair's WAW floor, as the straight-line walks charge it.
    ``charge`` may exclude a pair whose path cannot charge a focused junction;
    it never changes the overwrite tests that discover the windows."""
    tgt_of = tgt_of or {}
    asy = dict(zip(range(h, b + 1), async_read_rows(
        texts[h:b + 1], None if roles is None else roles[h:b + 1])))
    if er is None:
        er = earlier_reader_rows(arch, metas, texts) + (earlier_war_cap(),)
    late, bind, grd, cap = er
    # a producer the walks floor: no write barrier, or a value-no-op one
    fl_w = {j: ctrls[j][2] == 7 or (nosb is not None and bool(nosb[j]))
            for j in range(h, b + 1)}
    # a RAW edge's scoreboarded law producer takes its law only
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    fl_r = {j: fl_w[j] or raw_law_producer(arch, metas[j][3])
            for j in range(h, b + 1)}
    # likewise for a WAW law producer
    fl_wl = {j: not fl_w[j] and waw_law_producer(arch, metas[j][3])
             for j in range(h, b + 1)}
    wrows, rrows, urows = {}, {}, {}
    for j in range(h, b + 1):
        if _never_runs(texts[j]):
            continue            # it reads and writes nothing (@!PT)
        for r in war_reads(metas[j][0]):    # (not the bank read)
            rrows.setdefault(r, []).append(j)
        ug = not guard_may_skip(texts[j])
        for r in metas[j][1]:
            wrows.setdefault(r, []).append(j)
            if ug:
                urows.setdefault(r, []).append(j)
    edges = []
    pos_aware = chain is not None and getattr(chain, "position_aware", False)
    # the signatures the laws key on
    fs = fsigs if fsigs is not None else {j: metas[j][2] for j in range(h, b + 1)}

    def _low(cls, p, x, r, fl, pos):
        if unsafe is None or fl is None or roles is None or fsigs is None:
            return fl
        return _unsafe_rows.unsafe_floor(unsafe, cls, arch, fsigs[p],
                                         fsigs[x], _kind(r), pos, fl)

    def _raw(x, cw, r, sk):
        if charge is not None and not charge("raw", cw, x, r):
            return
        kd_ = _kind(r)
        gd = guard_reg_of(texts[x]) if kd_ in ("P", "UP") else None
        go = guard_only_reg(texts[x]) if gd == r else None
        dual = kd_ in ("P", "UP") and r == gd and r != go
        if not fl_w[cw]:
            if dual:
                fl = raise_to(
                    sb_raw_law(arch, fs[cw], fs[x], kd_ + ".G", sb_law_pdest(texts[cw], r)),
                    sb_raw_law(arch, fs[cw], fs[x], kd_ + ".D", sb_law_pdest(texts[cw], r)))
            else:
                kr_ = kd_ if kd_ not in ("P", "UP") else (kd_ + (".G" if r == gd else ".D"))
                fl = sb_raw_law(arch, fs[cw], fs[x], kr_, sb_law_pdest(texts[cw], r))
            if fl is not None:
                edges.append((x, cw, fl, "raw", r, fl, "law"))
            return
        # the rows' texts ride along: the law clamp asks the timing law about them
        pos = None if roles is None else _unsafe_rows.raw_pos(
            roles[cw], roles[x], r, texts[cw], texts[x])
        fl = flc = _raw_floor(pooled, arch, metas[cw][2], _kind(r), sk, pos,
                              None if fsigs is None else fsigs[cw],
                              None if fsigs is None else fsigs[x])
        if chain is not None and fsigs is not None:
            # the straight-line walks' RAW stack too (guard law, prod_lat, the estimate
            # tiers, urtc), clean and covered as they ask it: an unmined pair no
            # longer drops its edge, and never goes under the pooled floor
            lo = low_reg(metas[cw][1])
            h_ = 0 if lo is None or r == lo else 1
            kw_ = {"pos": pos} if pos_aware else {}
            if dual:
                # the guard read's query as before, raised by the operand read's at its own
                # position (floor_queries.prepare_fixed_raw asks the same two)
                kw_d = kw_ if pos is None or not pos_aware else {"pos": _unsafe_rows.with_texts(
                    (roles[cw][0].get(r, "d-1h0"),
                     _unsafe_rows.operand_position(roles[x][1].get(r, "?-1h0"))),
                    texts[cw], texts[x], r)}
                for kr_step, kw_step in ((kd_ + ".G", kw_), (kd_ + ".D", kw_d)):
                    a_ = (arch, metas[cw][2], kd_, sk, fsigs[cw], kr_step, fsigs[x])
                    fl = raise_to(fl, chain.raw(*a_, True, h_, **kw_step))
                    flc = raise_to(flc, chain.raw(*a_, False, h_, **kw_step))
            else:
                kr_ = kd_ if kd_ in ("R", "UR") else (kd_ + (".G" if r == gd else ".D"))
                a_ = (arch, metas[cw][2], kd_, sk, fsigs[cw], kr_, fsigs[x])
                fl = raise_to(fl, chain.raw(*a_, True, h_, **kw_))
                flc = raise_to(flc, chain.raw(*a_, False, h_, **kw_))
        fl, flc = _low("raw", cw, x, r, fl, pos), _low("raw", cw, x, r, flc, pos)
        if fl is not None:
            edges.append((x, cw, fl, "raw", r, flc, "pooled"))

    def _waw_law(x, pw, r):
        if charge is not None and not charge("waw", pw, x, r):
            return
        fl = sb_waw_law(arch, fs[pw], fs[x], _kind(r))
        if fl is not None:
            edges.append((x, pw, fl, "waw", r, fl, "law"))

    def _dep(cls, x, pw, r, sk):
        if charge is not None and not charge(cls, pw, x, r):
            return
        kd_ = _kind(r)
        fl = _dep_floor(pooled, cls, arch, metas[pw][2], sk, kd_)
        flc = None if fl is None else _dep_floor(pooled, cls, arch, metas[pw][2], sk, kd_,
                                                 covered=True)
        pos = None
        if unsafe is not None and roles is not None:
            pos = _unsafe_rows.dep_pos(roles[pw], roles[x], r, texts[pw], texts[x])
        if chain is not None and fsigs is not None:
            # the straight-line walks' WAW / WAR floor (verify_kernel's _dep_fl,
            # repair's _dep_m), clean and covered as they ask it, never under the pooled
            # floor: an unmined pair no longer drops its edge across the back edge
            lo = low_reg(metas[pw][1])
            half = 0 if cls != "waw" or lo is None or r == lo else 1
            kw_ = {"pos": pos} if pos is not None else {}
            if cls == "waw" and getattr(chain, "waw_regs", False):
                kw_["regs"] = (write_count(metas[pw][1], r), write_count(metas[x][1], r))
            a_ = (cls, arch, metas[pw][2], sk, fsigs[pw], fsigs[x])
            fl = raise_to(fl, chain.dep(*a_, True, half, kind=kd_, **kw_))
            flc = raise_to(flc, chain.dep(*a_, False, half, kind=kd_, **kw_))
            if cls == "war" and kd_ in ("P", "UP") and r == guard_reg_of(texts[pw]) \
                    and r != guard_only_reg(texts[pw]):
                # reader pw reads r as guard and operand: raised by the guard read's WAR, as the
                # straight-line walks raise it
                fl = raise_to(fl, chain.dep(*a_, True, half, kind=kd_ + ".G", **kw_))
                flc = raise_to(flc, chain.dep(*a_, False, half, kind=kd_ + ".G", **kw_))
        if cls == "war" and r in asy[pw]:
            o, oc = _order(x, pw, r, sk)
            fl, flc = raise_to(fl, o), raise_to(flc, oc)
        if fl is not None:
            if pos is not None:
                fl = _low(cls, pw, x, r, fl, pos)
                flc = _low(cls, pw, x, r, flc, pos)
            edges.append((x, pw, fl, cls, r, flc, "pooled"))

    def _order(x, p, r, sk):
        # an async reader's own write order to x, clean and covered: the pair's WAW floor
        # without the WAW law, which only lowers
        kd_ = _kind(r)
        o = _dep_floor(pooled, "waw", arch, metas[p][2], sk, kd_)
        oc = None if o is None else _dep_floor(pooled, "waw", arch, metas[p][2], sk, kd_,
                                               covered=True)
        if chain is not None and fsigs is not None:
            a_ = ("waw", arch, metas[p][2], sk, fsigs[p], fsigs[x])
            o = raise_to(o, chain.dep(*a_, True, kind=kd_))
            oc = raise_to(oc, chain.dep(*a_, False, kind=kd_))
        return o, oc

    def _earlier(x, p, r, sk):
        if charge is not None and not charge("war", p, x, r):
            return
        if not bind[p] or grd[p] == r:
            return
        fl = earlier_war_floor(arch, metas[p][2], sk, _kind(r), True,
                               late[p], cap)
        flc = None if fl is None else earlier_war_floor(arch, metas[p][2], sk, _kind(r),
                                                        False, late[p], cap)
        if r in asy[p]:
            o, oc = _order(x, p, r, sk)
            fl, flc = raise_to(fl, o), raise_to(flc, oc)
        if fl is not None:
            edges.append((x, p, fl, "war", r, flc, "earlier"))

    def _checks(p, u, r):
        return _dep_floor(pooled, "war", arch, metas[p][2], metas[u][2],
                          _kind(r)) is not None

    def _head_drops(p, head, rs, r):
        return any(p != rs[-1] or rs[0] < u or _checks(p, u, r) for u in head)

    walks = {}

    def _walks(kind, r, p):
        k = (kind, r, p)
        got = walks.get(k)
        if got is None:
            if kind == "w":
                got = _wrap_walk(h, b, tgt_of, p, frozenset(urows.get(r, ())))
            else:
                us = urows.get(r, ())
                got = _wrap_walk(h, b, tgt_of, p,
                                 frozenset(u for u in us if _checks(p, u, r)),
                                 frozenset(rrows[r]),
                                 frozenset(u for u in us if not _checks(p, u, r)))
            walks[k] = got
        return got

    def _writers(x, r):
        # one walk: the writes of [x, b] from the last unguarded one on; none when an
        # unguarded write of [h, x) ends every carried window
        ws = wrows.get(r)
        if not ws:
            return ()
        us = urows.get(r)
        if us and us[0] < x:
            return ()
        return ws[bisect.bisect_left(ws, us[-1] if us else x):]

    for x in range(h, b + 1):
        if _never_runs(texts[x]):
            continue
        rd, wr, sk = metas[x][0], metas[x][1], metas[x][2]
        if not tgt_of:
            for r in rd:
                for cw in _writers(x, r):
                    if fl_r[cw]:
                        _raw(x, cw, r, sk)
            for r in wr:
                for pw in _writers(x, r):
                    if fl_w[pw]:
                        _dep("waw", x, pw, r, sk)
                    elif fl_wl[pw]:
                        _waw_law(x, pw, r)
                rs = rrows.get(r)
                if not rs:
                    continue
                us = urows.get(r, ())
                latest = rs[-1] if rs[0] >= x else None
                lo = x if not us or us[-1] < x else us[-1]
                head = [u for u in us if u < x]
                for p in rs[bisect.bisect_left(rs, lo):]:
                    if ctrls[p][3] != 7:
                        continue            # the barrier gate's
                    if head and _head_drops(p, head, rs, r):
                        continue
                    if p == latest:
                        _dep("war", x, p, r, sk)
                    else:
                        _earlier(x, p, r, sk)
            continue
        for r in rd:
            for cw in wrows.get(r, ()):
                if fl_r[cw] and x in _walks("w", r, cw):
                    _raw(x, cw, r, sk)
        for r in wr:
            for pw in wrows[r]:
                if fl_w[pw] and x in _walks("w", r, pw):
                    _dep("waw", x, pw, r, sk)
                elif fl_wl[pw] and x in _walks("w", r, pw):
                    _waw_law(x, pw, r)
            for p in rrows.get(r, ()):
                if ctrls[p][3] != 7:
                    continue
                got = _walks("r", r, p).get(x, ())
                if (0, 1) in got or (0, 2) in got:
                    _dep("war", x, p, r, sk)
                if (1, 1) in got or (1, 2) in got:
                    _earlier(x, p, r, sk)
    return edges


def loop_window_rows(h, b, tgt_of, p, x):
    """The rows every path of the loop-carried window from p to x (next iteration) runs,
    whose stalls lengthen it at least 1:1.  Padding ``always`` rows only left a window
    starting at a skipped reader short."""
    skips = list(tgt_of.items())
    tail = {j for j in range(p + 1, b + 1) if not any(p <= s_ < j < t for s_, t in skips)}
    head = {j for j in range(h, x) if not any(s_ < j < t <= x for s_, t in skips)}
    return {p} | tail | head


def loop_covered(cls, p, x, h, b, tgt_of, always, stalls, ctrls, tok, xu):
    """True when a wait covers the loop-carried window from row p to row x of the next
    iteration, by the straight-line cover models over (p, b] then [h, x].  Setters,
    waits and orderers count only on ``always``; a reader or producer off it gets
    no cover, since its window may cross more back edges than this models."""
    if p not in always:
        return False
    cq, cqs, crq, crqs, crqr, crqg, cwr, cwo = tok
    seq = [(j, 0) for j in range(p + 1, b + 1)] + [(j, 1) for j in range(h, x + 1)]
    inf = float("inf")
    tt = {(p, 0): 0}
    for j, it in [(p, 0)] + seq:
        t0 = tt.get((j, it), inf)
        if t0 == inf:
            continue
        nxt = [(h, 1)] if j == b and it == 0 else \
            ([(j + 1, it)] if j < b else [])
        t = tgt_of.get(j)
        if t is not None:
            nxt.append((t, it))
        for k in nxt:
            if k[1] == 1 and k[0] > x:
                continue
            v = t0 + stalls[j]
            if v < tt.get(k, inf):
                tt[k] = v
    ls, lst, lsq, lsrq, lsa = [None] * 6, [0] * 6, [None] * 6, [None] * 6, [False] * 6
    lsx = [None] * 6    # the setter's row (XU_RCOVER's coverer forms)

    def _set(v, j, t):
        wb, rb = ctrls[j][2], ctrls[j][3]
        if wb != 7:
            ls[wb], lst[wb], lsa[wb] = v, t, j in always
            lsx[wb] = j
            lsq[wb], lsrq[wb] = cqs[j], crqs[j]
        if rb != 7:
            ls[rb], lst[rb], lsa[rb] = v, t, j in always
            lsrq[rb] = crqr[j]
            if rb != wb:
                lsq[rb] = None

    def _cov(mask, q, tab, t, ok=None):
        if q is None:
            return False
        while mask:
            bb = (mask & -mask).bit_length() - 1
            if ls[bb] and lsa[bb] and tab[bb] == q and t - lst[bb] >= 2 \
                    and (ok is None or ok[lsx[bb]]):
                return True
            mask &= mask - 1
        return False

    def _war(mask, t):
        ob = ctrls[p][2]
        return (_cov(mask, crq[p], lsrq, t)
                or (crqg[p] is not None and _cov(mask, crqg[p], lsrq, t))
                or (ob != 7 and t >= 2 and ls[ob] == 0 and (mask >> ob) & 1)
                or _cov(mask, cwr[p], lsq, t, cwo))

    _set(0, p, 0)
    cov = False
    for v, (j, it) in enumerate(seq, 1):
        t = tt.get((j, it))
        if t is None:
            continue
        mask = ctrls[j][4]
        if it == 1 and j == x:
            if cls != "war":    # a result window: RAW and WAW cover alike
                return cov or _cov(mask, cq[p], lsq, t)
            if cov or _war(mask, t) or (cq[p] is not None and cq[x] == cq[p]):
                return True
            break
        if mask and not cov and j in always:
            cov = _cov(mask, cq[p], lsq, t) if cls != "war" else _war(mask, t)
        _set(v, j, t)
    else:
        return False
    xrd, xor_ = xu
    if xrd is None or xrd[p] is None:
        return False
    # the XU_ORDER_TRIES latest orderers on the path before x, the latest first
    tried = itertools.islice((j for j, _it in reversed(seq[:-1]) if xor_.get(j)), XU_ORDER_TRIES)
    return any(xrd[p] in xor_[j] and j in always for j in tried)

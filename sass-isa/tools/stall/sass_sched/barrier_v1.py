"""The v1 barrier engine: straight-line, drain-all boundaries; the fail-closed fallback."""

from __future__ import annotations

import itertools

import sass_rw
import verify_barriers as _vb
from .barrier_rules import (arch_gates, BarrierPlan, cover_pipe_on, COVER_SCAN,
                            DIRECT_BR, DRAIN, ELIDE_W, group_wait_mask, _indirect_br, INF,
                            is_dest, _is_r, MERGE_FNF, MODS_NEEDED, NOBAR, barrier_policy, ROTATE,
                            _TGT_RE, _token_at_bar, token_index_mask, token_site_skip,
                            TOKEN_WAITERS, w_gated_out)


def _generate_v1(texts, stalls, ylds, metas, arch, addrs, elide):
    """The v1 plan: each event waited at its first linear deadline, every live index
    drained at a boundary row (branches, their backward targets, collectives)."""
    n = len(texts)
    roots = [m[3] for m in metas]
    bset = _v1_boundaries(texts, roots, addrs)
    dep_waits = _vb.depbar_group_waits(texts)  # LDGDEPBAR pin
    dep_sets = _vb.depbar_set_waits(texts)     # and a bare DEPBAR {..} (D177)
    # the cp.async token and (law Z3) the bulk FLUSH sit on the group wait's index
    pins = {i: _vb.token_index_pin(texts, i, dep_waits, dep_sets, roots)
            for i, r in enumerate(roots) if r in ("LDGDEPBAR", "UTMACMDFLUSH")
            } if dep_waits or dep_sets else {}
    want_w, want_r, w_dl, r_dl, exempt, w_op = _v1_events(
        texts, metas, roots, arch_gates(arch), bset, elide, pins)
    cyc = list(itertools.accumulate(stalls[:n], initial=0))  # cyc[i]: row i's issue cycle

    # Linear simulation: index assignment and wait emission.
    wrt = [NOBAR] * n
    red = [NOBAR] * n
    wat = [0] * n
    diags = []
    state = [None] * 6  # idx -> (ev, set_pos, deadline, kind, root)
    planned = {}  # pos -> [(idx, ev), ...]
    # ev -> True when its deadline is a group wait, whose operand waits it (D176)
    by_operand = {}
    reserved = set()  # indices a token's group wait freed (D176)
    last = {"w": (-9, None), "r": (-9, None)}  # fresh-alloc trains
    ev_n = 0

    def _wait(b, i):
        st = state[b]
        delta = cyc[i] - cyc[st[1]]
        if delta < 2 and not exempt[st[1]]:
            diags.append(("setwait_lt2", i, b, (st[1], delta)))
        state[b] = None

    def _alloc(i, kind, dl, root, sib=None, force=None, op=False):
        """Place one barrier event; returns the index used. Lowest-free, +1
        rotation in trains, else an S9 merge (same kind+root first, never the
        same-row sibling) moving the wait to the earliest deadline. ``force``
        (the LDGDEPBAR token's DEPBAR operand) is not a choice. ``op``: the
        deadline is a group wait, which releases the index and emits no bit."""
        nonlocal ev_n
        if MERGE_FNF and kind == "r" and dl is None:
            # A deadline-less token/store train re-sets the live same-root index.
            for b in range(6):
                st = state[b]
                if (b != sib and st is not None and st[2] is None
                        and st[3:] == ("r", root)):
                    state[b] = (ev_n, i, None, "r", root)
                    ev_n += 1
                    return b
        free = [b for b in range(6) if state[b] is None]
        if isinstance(force, tuple):  # the indices a token's sets allow (D177)
            # a free one, else the live one waited last (a wait soon after is S7)
            b = next((x for x in force if state[x] is None), None)
            if b is None:
                b = max(force, key=lambda x: n if state[x][2] is None else state[x][2])
        elif force is not None:
            b = force
        elif free:
            # an index a token's group wait freed is taken last (the cfg engine's shadow)
            usable = [x for x in free if x not in reserved] or free
            b = usable[0]
            lp, li = last[kind]
            if ROTATE and i - lp <= 3 and li is not None and li + 1 in usable:
                b = li + 1  # +1 rotation in producer trains (2.2)
            last[kind] = (i, b)
        else:
            # never a victim whose planned wait lands under 2 cycles after this set (S7)
            cands = [x for x in range(6) if x != sib]
            ok = [x for x in cands if not (state[x][2] is not None and i < state[x][2]
                                           and cyc[state[x][2]] - cyc[i] < 2)] or cands
            b = min(ok, key=lambda b: (0 if state[b][3:] == (kind, root)
                                       else 1 if state[b][3] == kind else 2,
                                       b))
        if state[b] is not None:  # an S9 merge: the wait moves to the earlier deadline
            old, old_op = state[b][2], by_operand.get(state[b][0], False)
            # a group wait drains the whole index, so it ends both; a wait bit on the
            # same row is the stronger
            if old is not None and (dl is None or old < dl or (old == dl and not old_op)):
                dl, op = old, old_op
            diags.append(("merge_pin" if force is not None else "merge_pressure", i, b, root))
        state[b] = (ev_n, i, dl, kind, root)
        if dl is not None:
            planned.setdefault(dl, []).append((b, ev_n))
            by_operand[ev_n] = op
        ev_n += 1
        return b

    for i in range(n):
        mask = 0
        for b, ev in planned.pop(i, ()):
            st = state[b]
            if st is not None and st[0] == ev:  # not already drained
                if by_operand[ev]:
                    state[b] = None  # the group wait's operand waits it (D176)
                    reserved.add(b)
                    continue
                _wait(b, i)
                mask |= 1 << b
        if i in bset:
            for b in range(6):
                if state[b] is not None:
                    _wait(b, i)
                    mask |= 1 << b
        wat[i] = mask  # waits apply before sets (S8)
        tok = pins.get(i)
        if want_w[i]:
            wrt[i] = _alloc(i, "w", w_dl[i], roots[i],
                            force=tok if roots[i] == "LDGDEPBAR" else None, op=w_op[i])
        if want_r[i]:
            red[i] = _alloc(i, "r", r_dl[i], roots[i], sib=wrt[i] if wrt[i] != NOBAR else None,
                            force=tok if roots[i] == "UTMACMDFLUSH" else None)
    return BarrierPlan(wrtdb=wrt, readb=red, watdb=wat, diags=diags,
                       cflow="v1")


def linear_deadlines(texts, metas, roots, gates):
    """Per row: the first later toucher of a dest (RAW/WAW), the first later writer of
    an R source (WAR), the next EXIT (D135) and the next token waiter (+ BAR)."""
    n = len(texts)
    w_first_use = [None] * n
    r_first_write = [None] * n
    next_exit = [None] * n
    next_tok = [None] * n
    next_tokbar = [None] * n  # + BAR: SYNCS token deadline
    next_touch = {}
    next_write = {}
    # D135: the next EXIT is a deadline of a uniform-destination write.
    uexit = _vb.uniform_exit_arch(gates.canon)
    nx = nt = ntb = None
    for i in range(n - 1, -1, -1):
        reads, writes = metas[i][0], metas[i][1]
        wf = min((next_touch.get(d, INF) for d in writes
                  if is_dest(d)), default=INF)
        # Plus the law X / Y UR sources (D18).
        ur_x = _vb.ur_war_sources(roots[i], texts[i], reads)
        rf = min((next_write.get(s, INF) for s in reads
                  if _is_r(s) or s in ur_x), default=INF)
        w_first_use[i] = wf if wf < INF else None
        r_first_write[i] = rf if rf < INF else None
        next_exit[i], next_tok[i], next_tokbar[i] = nx, nt, ntb
        for s in reads:
            next_touch[s] = i
        for d in writes:
            next_touch[d] = i
            next_write[d] = i
        if uexit and roots[i] == "EXIT":
            nx = i
        if roots[i] in TOKEN_WAITERS:
            nt = ntb = i
        elif roots[i] == "BAR" or roots[i] in _vb.MBAR_ROOTS:
            ntb = i
    return w_first_use, r_first_write, next_exit, next_tok, next_tokbar


def _v1_boundaries(texts, roots, addrs):
    """Rows where v1 waits every live index."""
    addr_to_idx = {a: i for i, a in enumerate(addrs)}
    bset = set()
    for i, root in enumerate(roots):
        # Collective control is not followed, and a branch drains at its source: a wait
        # at the first linear consumer does not dominate the taken edge.
        if root in DRAIN or root in DIRECT_BR or _indirect_br(root) \
                or root == "ENDCOLLECTIVE" or _vb.is_collective(root, texts[i]):
            bset.add(i)
        if root in DIRECT_BR:
            m = _TGT_RE.search(texts[i])
            tgt = addr_to_idx.get(int(m.group(1), 16)) if m else None
            if tgt is not None and tgt <= i:
                bset.add(tgt)  # backward branch: close the loop
    return bset


def _v1_token_stops(texts, roots, bset, cm):
    """Per row r, on the straight line v1 sees from r (D176): ``(row, True)`` for the
    first full group wait draining every index in mask ``cm`` or ``(row, False)`` for a
    boundary, whose drain-all waits the token, whichever comes first; None when an EXIT or
    KILL (guarded or not: the path may end there) or the kernel's end comes first, and
    everywhere when no row drains ``cm`` (today's deadlines, as the cfg engine keeps)."""
    n = len(texts)
    out = [None] * (n + 1)
    if not any(roots[r] == "DEPBAR" and group_wait_mask(texts[r]) & cm == cm for r in range(n)):
        return out
    for r in range(n - 1, -1, -1):
        if roots[r] == "DEPBAR" and group_wait_mask(texts[r]) & cm == cm:
            out[r] = (r, True)
        elif r in bset:
            out[r] = (r, False)
        elif roots[r] in ("EXIT", "KILL"):
            out[r] = None
        else:
            out[r] = out[r + 1]
    return out


def _v1_events(texts, metas, roots, gates, bset, elide, pins=None):
    """Which rows set a write / read barrier and each event's deadline row, after the
    same-queue write elision: (want_w, want_r, w_dl, r_dl, exempt, w_op), ``w_op[i]``
    True when the deadline is a group wait (D176). ``pins``: token_index_pin per token
    row."""
    n = len(texts)
    war_mech, imma_war = gates.war_mech, gates.imma_war
    w_first_use, r_first_write, next_exit, next_tok, next_tokbar = linear_deadlines(
        texts, metas, roots, gates)
    want_w = [False] * n
    want_r = [False] * n
    w_dl = [None] * n  # wait position for the W event
    r_dl = [None] * n
    exempt = [False] * n
    w_op = [False] * n
    rmode = [None] * n
    gw = {}  # token index mask -> _v1_token_stops
    for i, root in enumerate(roots):
        if w_gated_out(root, texts[i], gates):
            continue  # fixed-latency on this arch
        mods = sass_rw.parse_inst(texts[i])[3] if root in MODS_NEEDED else ()
        w, wtok, ex, r = barrier_policy(i, root, metas[i], mods,
                                 w_first_use[i], war_mech=war_mech,
                                 imma_war=imma_war)
        rmode[i] = r
        if w:
            want_w[i] = True
            exempt[i] = ex
            if ex:  # USETMAXREG: next-inst wait
                w_dl[i] = i + 1 if i + 1 < n else None
            elif root == "LDGDEPBAR" and (g := _v1_token_stop(
                    texts, roots, bset, i, (pins or {}).get(i), gw)) is not None:
                # a group wait (its operand) or a boundary (its drain) waits the token
                # first, so the TOKEN_WAITERS rows before it wait nothing
                w_dl[i], w_op[i] = g if g[1] else (None, False)
            elif wtok:
                dl = next_tokbar[i] if _token_at_bar(root, mods) \
                    else next_tok[i]
                # A SYNCS or .S token skips non-consumers (an init of another
                # mbarrier, an op with no mbarrier or shared-memory access).
                skip = token_site_skip(root, mods, texts[i], texts, roots)
                while skip is not None and dl is not None and skip(dl):
                    dl = next_tokbar[dl]
                w_dl[i] = dl
            else:
                w_dl[i] = w_first_use[i]
                if next_exit[i] is not None and _vb.uniform_dests(
                        [d for d in metas[i][1] if is_dest(d)]):
                    w_dl[i] = min(next_exit[i], INF if w_dl[i] is None
                                  else w_dl[i])

    # S1's only legal write elision: a later same-queue scoreboarded op whose
    # wait lands at or before i's first consumer, with no boundary between.
    bnd = list(itertools.accumulate((i in bset for i in range(n)), initial=0))  # before p
    elide_w = ELIDE_W if elide is None else elide
    cpipe = [cover_pipe_on(gates.canon, r, t) for r, t in zip(roots, texts)]
    for i in range(n - 1, -1, -1):
        root = roots[i]
        if root not in elide_w or not want_w[i]:
            continue
        fu = w_dl[i]
        if fu is None or bnd[fu] - bnd[i + 1]:
            continue
        if root == "LDS" and sass_rw.parse_inst(texts[i])[3]:
            continue  # width gate: plain LDS only
        pipe = cpipe[i]
        if pipe is None:
            continue
        for j in range(i + 1, min(fu, i + COVER_SCAN) + 1):
            if (want_w[j] and not exempt[j] and cpipe[j] == pipe
                    and not _vb.guard_of(texts[j])
                    and w_dl[j] is not None and w_dl[j] <= fu):
                want_w[i] = False  # covered by j's wait
                break

    # Readb decisions after elision: sibling cover may cite only emitted wrtdbs.
    for i in range(n):
        r = rmode[i]
        if not r:
            continue
        j = r_first_write[i]
        if r == "war":
            if j is None:
                continue  # no later writer: WAR-free
            # Sibling cover (S4): the producer's wrtdb wait before the overwriter.
            if want_w[i] and w_dl[i] is not None and w_dl[i] <= j:
                continue
        want_r[i] = True
        r_dl[i] = j

    return want_w, want_r, w_dl, r_dl, exempt, w_op


def _v1_token_stop(texts, roots, bset, i, pin, cache):
    """``_v1_token_stops`` past the token row i, which takes ``pin``'s index, else any;
    ``cache``: index mask -> its _v1_token_stops."""
    cm = token_index_mask(pin)
    if cm not in cache:
        cache[cm] = _v1_token_stops(texts, roots, bset, cm)
    return cache[cm][i + 1]

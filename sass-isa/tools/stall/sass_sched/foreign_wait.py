"""Scoreboard events whose completion may wait on another warp: an additive fill adds no wait there.

Almost every scoreboard event completes on its own warp's progress: a load returns, a pipe
finishes, the warp's own TMA or MMA reads its operands. A handful may wait for other warps (or a
peer CTA). A wait the fill adds for one of them, where ptxas did not wait for it, holds this warp
until the other warps get there. For mbarrier.try_wait that is a stall of up to the hardware's
suspend limit on every pass of ptxas's retry loop (the limit expires, the scoreboard releases with
the predicate false, and the loop goes round again), possibly serialising warps, which is exactly
the waiting the additive tier promises not to add. The other forms fail closed, because nothing
measures them. The census of every scoreboard-setting form in the fleet's compiler code
(126,813 pool kernels and 244.9 M row-cache encodings over
rsi_core.arches.ALL_ARCHS) names them:

- ``SYNCS.PHASECHK.TRANS64.TRYWAIT`` and ``USYNCS``'s (mbarrier.try_wait), both kinds: it may suspend, up to a time limit, until the
  phase completes, which other warps' arrivals, a peer CTA's or transaction bytes finish, and
  ptxas lets work other warps need (UTCBAR, SYNCS.ARRIVE, BAR.SYNC) issue while one is pending.
  Plain PHASECHK (test_wait) never suspends, and is local.
- ``B2R.RESULT``'s write barrier: a barrier reduction's result exists once every warp arrived.
- the read barrier of a ``BAR`` that names registers (BAR.SYNC.DEFER_BLOCKING Rx, Ry; BAR.ARV id,
  Rn; BAR.RED with a register): nothing measures whether that read releases at the arrival or at
  the barrier's completion, so it fails closed.
- ``UTCATOMSWS.2CTA``'s write barrier: the 2-CTA tensor-memory allocator reaches the peer CTA's,
  which no evidence covers (fail closed; ptxas waits it on the next row, so it costs nothing).

Every other event is local only where the census saw its root set that kind of barrier and found
it completing on the warp's own progress (``LOCAL_W``, ``LOCAL_R``; within SYNCS and USYNCS, the
exact forms ``LOCAL_SYNCS`` names). A root or form the census never saw is unmeasured, so both its
kinds count as possibly waiting on another warp (fail closed): an undecoded SYNCS form among them,
as the census found.

The rule is on the event, wherever it sits, because indices are shared: a wait on index k at a row
waits for every event that may be pending on k there, whichever wait bit it is (one the fill added,
or one ptxas wrote for a different producer). So ``check`` follows each such event of the output
through the control flow, and judges each row that waits for one by where its producer stands:

- A pinned producer (a row the fill kept, with ptxas's text and ptxas's SET for that kind) may be
  waited only by ptxas's own wait for it, on a row the fill kept. That reading holds only while the
  control structure is ptxas's: every control-transfer row the fill kept goes exactly where its twin
  goes, and only to rows the fill kept, and every transfer among the rows the edit moved or wrote
  stays inside its own run of them. Then the instance a wait finds is the one ptxas's wait found,
  without counting loop trips. When the edit changed the control structure, no wait for it counts,
  ptxas's own kept bits included: nothing then tells which instance a wait finds, and a kept bit
  may now wait on every trip of a loop the edit made around the event, which is waiting the
  additive tier promises not to add. The fill refuses, and the ladder falls back to minimal-pin as
  on main.
- A free producer (a row the edit moved or wrote) gets no credit from ptxas's waits, because the
  edit may have moved it across a loop's back edge. It may be waited only at its own dependency
  sites (the plan's ``foreign_sites``), as the edit's new events are.

A free row's event of these forms takes an index of its own (barriers), and other free events avoid
the indices these hold.
"""
from __future__ import annotations

import re

from rsi_core.sass_text import depbar_form, depbar_named as _depbar_named, may_skip

NOBAR = 7
_BAR_REG = re.compile(r"\bR\d+\b")
_BOTH = frozenset(("w", "r"))
















LOCAL_W = frozenset("""
    ATOM ATOMG ATOMS BMOV BREV CCTL DADD DFMA DMMA DMUL DSETP F2F F2I FCHK FENCE FLO FRND HADD2
    HFMA2 HMMA HMUL2 HSET2 HSETP2 I2F IMMA LD LDC LDCU LDG LDGDEPBAR LDGMC LDL LDS LDSM LDTM MATCH
    MOVM MUFU POPC QSPC R2UR REDUX S2R S2UR SHFL SULD TEX TLD TLD4 TXD TXQ USETMAXREG
    USETSHMSZ UTCATOMSWS VIADD""".split())
LOCAL_R = frozenset("""
    ATOM ATOMG ATOMS BAR BMOV BREV CCTL DADD DFMA DMMA DMUL DSETP F2F F2I FCHK FLO FRND HADD2
    HFMA2 HMMA HMUL2 HSET2 I2F IMMA LD LDC LDG LDGMC LDGSTS LDL LDS LDSM MATCH MEMBAR MOVM MUFU
    POPC QSPC R2UR RED REDG REDUX SHFL ST STAS STG STL STS STSM STTM SURED SUST TEX TLD
    UBLKCP UBLKL2CCTL UBLKPF UBLKRED UGETNEXTWORKID UMEMSETS UTCATOMSWS UTCBAR UTCCP
    UTCHMMA UTCIMMA UTCOMMA UTCQMMA UTMACCTL UTMACMDFLUSH UTMAL2CCTL UTMALDG UTMAPF UTMAREDG
    UTMASTG VIADD""".split())



LOCAL_SYNCS = {
    "SYNCS": frozenset(("ARRIVE.TRANS64", "ARRIVE.TRANS64.A1T0", "ARRIVE.TRANS64.ART0",
                        "ARRIVE.TRANS64.RED", "ARRIVE.TRANS64.RED.A0TR", "ARRIVE.TRANS64.RED.A0TX",
                        "ARRIVE.TRANS64.RED.A1T0", "ARRIVE.TRANS64.RED.ART0", "CCTL.IV",
                        "CCTL.IVALL", "EXCH.64", "PHASECHK.TRANS64")),
    "USYNCS": frozenset(("EXCH.64", "PHASECHK.TRANS64")),
}


def _split(text):
    """(opcode with its modifiers, operand text) of one row, without its guard."""
    t = re.sub(r"^\s*@!?U?P(?:[0-6]|T)\s+", "", str(text or "")).split(";", 1)[0].strip()
    parts = t.split(None, 1)
    return (parts[0] if parts else ""), (parts[1] if len(parts) > 1 else "")


def kinds(text):
    """The barrier kinds ("w", "r") of the row ``text`` whose completion may wait on another warp:
    the forms the module docstring names, and every kind the census never saw complete locally
    for the row's root or form (fail closed)."""
    op, operands = _split(text)
    root, _dot, mods = op.partition(".")
    if root in LOCAL_SYNCS:
        return frozenset() if mods in LOCAL_SYNCS[root] else _BOTH
    out = set()
    if root not in LOCAL_W:
        out.add("w")
    if root not in LOCAL_R or (root == "BAR" and _BAR_REG.search(operands)):
        out.add("r")
    if root == "UTCATOMSWS" and "2CTA" in mods.split("."):
        out.add("w")
    return frozenset(out)


def event_kinds(text, wrtdb, readb):
    """``kinds`` of the row, restricted to the barriers it sets (an index 0-5)."""
    sets = {"w": wrtdb, "r": readb}
    return frozenset(kd for kd in kinds(text)
                     if sets[kd] is not None and 0 <= sets[kd] <= 5)


def depbar_named(text):
    """The indices a DEPBAR row names, as a mask: ``DEPBAR.LE SBn, k`` (any count, a register
    included, guarded or not) and every index of a ``{..}`` list, the combined form's included. A
    row that names an index may wait for what is pending there, at least in part, so this is the
    upper bound, and a spelling the parser does not know may name any."""
    return sum(1 << b for b in _depbar_named(depbar_form(text)))


class _Program:
    """One program's control flow and fields, for the pending-event flow."""

    def __init__(self, texts, addrs, metas, wrtdb, readb, watdb):
        from . import cfg as _cfg
        # wait_keep imports cfg, so it loads here: barriers imports this module at load time and
        # must still import when sass_sched.cfg cannot.
        from . import wait_keep as _keep
        from .barrier_rules import group_wait_mask
        self.texts, self.wrtdb, self.readb = list(texts), list(wrtdb), list(readb)
        n = len(self.texts)
        if metas is None:
            from analyze_deps import classify_cached
            metas = [classify_cached(t, allow_guess=True) for t in self.texts]
        self.cfg = cfg = _cfg.build_cfg(self.texts, addrs, metas)
        extra, self.unresolved, roots = _keep._transfers(self.texts, addrs, metas, cfg)
        bo = cfg.block_of
        # the blocks a resolved RET returns to: a CALL whose callee returns there reaches its
        # continuation only through the callee, the way the walks' return stack has it
        ret_to = set()
        for k, r in enumerate(roots):
            if r == "RET" and k not in self.unresolved:
                ret_to |= extra.get(bo[k], set())
        self.succ = []
        for b, (lo, hi) in enumerate(cfg.blocks):
            last = hi - 1
            out = set(extra.get(b, set()))
            for v, kind in cfg.raw_succ[b]:
                if (kind == "call" and hi > lo and roots[last] == "CALL"
                        and last not in self.unresolved and not may_skip(self.texts[last])
                        and v in ret_to):
                    continue  # an unconditional CALL: its callee's RETs carry the flow on
                out.add(v)
            self.succ.append(sorted(out))
        self.roots, self.extra = list(roots), extra
        self.fk = [event_kinds(t, w, r) for t, w, r in zip(self.texts, self.wrtdb, self.readb)]
        dep = [roots[k] == "DEPBAR" for k in range(n)]
        # what a row retires (its wait bits and a DEPBAR's outright drain), and what it waits for
        # at least in part (its wait bits and every index a DEPBAR names)
        self.retire = [(int(watdb[k]) | (group_wait_mask(self.texts[k]) if dep[k] else 0)) & 0x3F
                       for k in range(n)]
        self.waits = [(int(watdb[k]) | (depbar_named(self.texts[k]) if dep[k] else 0)) & 0x3F
                      for k in range(n)]
        self.entry = self._fixpoint()

    def index_of(self, row, kind):
        x = self.wrtdb[row] if kind == "w" else self.readb[row]
        return x if x is not None and 0 <= x <= 5 else None

    def step(self, k, st):
        """Row k's waits, then its own SETs, on ``st`` (six sets of (row, kind)) in place. A wait
        that retires an instruction's write barrier retires its read barrier too: the instruction
        completed, its source reads included."""
        m = self.retire[k]
        if m:
            for x in range(6):
                if (m >> x) & 1 and st[x]:
                    done, st[x] = st[x], set()
                    for q, kd in done:
                        if kd == "w":
                            xr = self.index_of(q, "r")
                            if xr is not None:
                                st[xr].discard((q, "r"))
        for kd in self.fk[k]:
            x = self.index_of(k, kd)
            if x is not None:
                st[x].add((k, kd))

    def _fixpoint(self):
        blocks, nb = self.cfg.blocks, len(self.cfg.blocks)
        empty = tuple(frozenset() for _ in range(6))
        entry = [None] * nb
        if not nb or not any(self.fk):
            return [empty] * nb
        reach, stack = set(), [0]
        while stack:
            b = stack.pop()
            if b not in reach:
                reach.add(b)
                stack.extend(self.succ[b])
        # the entry block and the blocks no edge reaches (entries the CFG has no edge to) start empty
        work = [b for b in range(nb) if b == 0 or b not in reach]
        for b in work:
            entry[b] = empty
        while work:
            b = work.pop()
            st = [set(x) for x in entry[b]]
            for k in range(*blocks[b]):
                self.step(k, st)
            out = tuple(frozenset(x) for x in st)
            for v in self.succ[b]:
                old = entry[v]
                nw = out if old is None else tuple(old[x] | out[x] for x in range(6))
                if nw != old:
                    entry[v] = nw
                    work.append(v)
        return [e if e is not None else empty for e in entry]

    def states(self, rows):
        """{row: the pending sets at its entry} for ``rows``."""
        want = set(rows)
        out = {}
        for b in sorted({self.cfg.block_of[k] for k in want}):
            st = [set(x) for x in self.entry[b]]
            for k in range(*self.cfg.blocks[b]):
                if k in want:
                    out[k] = tuple(frozenset(x) for x in st)
                self.step(k, st)
        return out

    def pending_at_unresolved(self):
        """An unresolved transfer row where one of these events may still be pending as control
        leaves it, else None: past it the flow cannot follow the event."""
        for k in sorted(self.unresolved):
            b = self.cfg.block_of[k]
            st = [set(x) for x in self.entry[b]]
            for r in range(self.cfg.blocks[b][0], k + 1):
                self.step(r, st)
            if any(st):
                return k
        return None


#: the roots whose text ends in a target address (WARPSYNC.COLLECTIVE's is its region's end; a plain
#: WARPSYNC's literal is a mask): an insertion moves every address after it, so a row is matched with
#: its twin without it, and the targets are compared as rows (_same_control)
_ADDR_ROOTS = ("BRA", "JMP", "CALL", "BSSY")
_ADDR_TAIL = re.compile(r"\s*,?\s*-?0x[0-9a-fA-F]+\s*$")


def _norm(text, root=""):
    t = " ".join(str(text or "").split(";", 1)[0].split())
    if root in _ADDR_ROOTS or (root == "WARPSYNC" and ".COLLECTIVE" in t):
        t = _ADDR_TAIL.sub("", t)
    return t


def _is_transfer(root):
    """A control-transfer row: every root that ends a block (branches, jump tables, CALL, RET, EXIT,
    BSYNC, WARPSYNC, ...), plus BSSY (it names a reconvergence point) and a trap."""
    from barrier_rules import BOUNDARY_ROOTS
    from .cfg import indirect
    return root in BOUNDARY_ROOTS or root in ("BSSY", "BPT", "ENDCOLLECTIVE") or indirect(root)


def _succ_rows(prog, k):
    """{(row, kind)}: where transfer row k's block goes next (its CFG successors, a resolved CALL's
    callee, a RET's continuations and a jump table's landings), each as its block's first row; None
    when k does not end its block (BSSY)."""
    blocks = prog.cfg.blocks
    b = prog.cfg.block_of[k]
    if blocks[b][1] - 1 != k:
        return None
    out = {(blocks[v][0], kind) for v, kind in prog.cfg.raw_succ[b]}
    out.update((blocks[v][0], "x") for v in prog.extra.get(b, ()))
    return frozenset(out)


def _runs(n, kept):
    """{row: (lo, hi)}: the run [lo, hi) of consecutive rows not kept that holds each such row."""
    run, k = {}, 0
    while k < n:
        if kept[k]:
            k += 1
            continue
        lo = k
        while k < n and not kept[k]:
            k += 1
        run.update((j, (lo, k)) for j in range(lo, k))
    return run


def _self_contained(prog, k, lo, hi):
    """Transfer row k, in a run [lo, hi) of rows not kept, goes nowhere but that run and the row
    after it, and it is resolved."""
    succ = None if k in prog.unresolved else _succ_rows(prog, k)
    return bool(succ) and all(lo <= t <= hi for t, _kind in succ)


def _same_control(out, ref, kept, twin):
    """True when the edit changed no control structure, compared row for row (not through a
    depth-first walk's back edges, which a CALL in a loop to a function called before it makes
    disagree with the program's own loops). The rows the fill kept keep ptxas's
    order; each control-transfer row it kept goes exactly where its twin goes, and only to kept
    rows, or to a row the edit rewrote in place (its twin sits between the same two kept rows): a
    target the edit moved or inserted may sit anywhere relative to ptxas's loops;
    and on either side, each transfer among the rows not kept goes nowhere but its own run of them
    and the row after it."""
    n, nr = len(out.texts), len(ref.texts)
    skel = [k for k in range(n) if kept[k]]
    if any(twin(a) >= twin(b) for a, b in zip(skel, skel[1:])):
        return False
    rkept = [False] * nr
    for k in skel:
        rkept[twin(k)] = True
    orun, rrun = _runs(n, kept), _runs(nr, rkept)

    def around(flags, mapped, m):
        """(previous, next) kept row around each row, mapped."""
        prev, nxt, last = [None] * m, [None] * m, None
        for i in range(m):
            prev[i] = last
            if flags[i]:
                last = mapped(i)
        last = None
        for i in range(m - 1, -1, -1):
            nxt[i] = last
            if flags[i]:
                last = mapped(i)
        return list(zip(prev, nxt))
    ogap, rgap = around(kept, twin, n), around(rkept, lambda r: r, nr)

    def target(t):
        """A kept transfer's target as ptxas's row: a kept row's twin, or a row rewritten in place;
        None for a moved or inserted row."""
        if kept[t]:
            return twin(t)
        rt = twin(t)
        return rt if rt is not None and ogap[t] == rgap[rt] else None
    for k in range(n):
        if not _is_transfer(out.roots[k]):
            continue
        if not kept[k]:
            if not _self_contained(out, k, *orun[k]):
                return False
            continue
        rk = twin(k)
        if k in out.unresolved or rk in ref.unresolved:
            if (k in out.unresolved) != (rk in ref.unresolved):
                return False
            # the same unresolved transfer on both sides: no event of these is pending as control
            # leaves it (check raises otherwise), so no path from an issue to a wait crosses it
            continue
        a, b = _succ_rows(out, k), _succ_rows(ref, rk)
        if (a is None) != (b is None):
            return False
        if a is not None:
            mapped = frozenset((target(t), kind) for t, kind in a)
            if any(r is None for r, _kind in mapped) or mapped != b:
                return False
    return all(rkept[r] or _self_contained(ref, r, *rrun[r])
               for r in range(nr) if _is_transfer(ref.roots[r]))


def check(texts, addrs, metas, wrtdb, readb, watdb, input_watdb, ref=None, sites=None,
          pinned=None):
    """The rows of a fill's output (``wrtdb``/``readb``/``watdb``) that would wait for one of these
    events where the reference did not: [(row, index, producer row)], at most one per row and
    index, in row order.

    ``ref`` = (texts, wrtdb, readb, watdb, addrs, rows): the reference program (ptxas's) and each
    output row's row in it (None for an inserted row); None reads the output's own SETs with
    ``input_watdb`` as the waits, row for row (a fill that kept every SET). ``pinned``: per output
    row, whether the fill kept its SETs; the fill passes its own. None reads every row as kept when
    the output keeps ptxas's row order, else none (a caller that moved rows must say which).
    ``sites`` ({(row, kind): rows}, the plan's dependency sites) are where a free producer's event
    may be waited. The module docstring has the rule. Raises when the control flow cannot be
    built, or when one of these events may be pending at a transfer it cannot follow (the caller
    refuses)."""
    n = len(texts)
    if not any(event_kinds(t, w, r) for t, w, r in zip(texts, wrtdb, readb)):
        return []
    out = _Program(texts, addrs, metas, wrtdb, readb, watdb)
    u = out.pending_at_unresolved()
    if u is not None:
        raise ValueError("an event that may wait for other warps may be pending at row %d, a "
                         "transfer the control flow cannot follow" % u)
    if ref is None:
        ref = (texts, wrtdb, readb, input_watdb, addrs, list(range(n)))
    rtexts, rw, rr, rwat, raddrs, rows = ref
    nr = len(rtexts)

    def twin(k):
        r = rows[k]
        return r if r is not None and 0 <= r < nr else None

    cand = []
    st_out = out.states([k for k in range(n) if out.waits[k]])
    for k, st in st_out.items():
        for x in range(6):
            if (out.waits[k] >> x) & 1:
                cand.extend((k, x, p, kd) for p, kd in st[x])
    if not cand:
        return []
    if pinned is None:
        tw = [r for r in map(twin, range(n)) if r is not None]
        pinned = [all(a < b for a, b in zip(tw, tw[1:]))] * n
    kept = [False] * n
    rprog = None
    if any(pinned[k] and twin(k) is not None for k in range(n)):
        rmetas = metas if list(rtexts) == list(texts) else None
        rprog = _Program(rtexts, raddrs, rmetas, rw, rr, rwat)
        # a kept row: one the fill pinned, with ptxas's text
        kept = [bool(pinned[k]) and twin(k) is not None
                and _norm(texts[k], out.roots[k]) == _norm(rtexts[twin(k)], rprog.roots[twin(k)])
                for k in range(n)]
    # a pinned producer: a kept row with ptxas's SET for that kind
    pin = {(p, kd): (kept[p] and kd in rprog.fk[twin(p)] and rprog.index_of(twin(p), kd) == x)
           for _k, x, p, kd in cand}
    rst, same = {}, False
    if any(pin.values()):
        rst = rprog.states(sorted({twin(k) for k, _x, p, kd in cand
                                   if pin[(p, kd)] and twin(k) is not None}))
        same = _same_control(out, rprog, kept, twin)
    hits = {}
    for k, x, p, kd in sorted(cand):
        rk = twin(k)
        if not pin[(p, kd)]:
            ok = k in (sites or {}).get((p, kd), ())  # a free producer: its own sites only
        elif same:
            # ptxas's own wait for that same event, on a row the fill kept: a row the edit moved
            # gets no credit from its twin, since the move may cross the loop's back
            # edge
            ok = (kept[k] and bool((rprog.waits[rk] >> x) & 1)
                  and (twin(p), kd) in rst[rk][x])
        else:



            ok = False
        if not ok and (k, x) not in hits:
            hits[(k, x)] = p
    return [(k, x, p) for (k, x), p in sorted(hits.items())]


def note(texts, row, index, producer, free=False):
    """The refusal's words; ``free``: the producer is a row the fill did not keep."""
    why = ("row %d is a row the edit moved or wrote, so a wait for it counts only where its own "
           "registers need it" % producer if free else
           "ptxas did not wait for it at that row")
    return ("row %d would wait on index %d while row %d (`%s`) may still be pending there, and "
            "%s. That event may wait for other warps (an mbarrier phase, a barrier reduction or a "
            "barrier's register read), so the wait could hold this warp for them on every pass; the "
            "fill adds no such wait. Move the edit past ptxas's own wait for row %d, or give the "
            "edit's rows explicit control words"
            % (row, index, producer, str(texts[producer]).split(";", 1)[0].strip(), why, producer))

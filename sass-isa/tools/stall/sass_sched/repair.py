'sass_sched.repair: targeted repair of a kept scoreboard plan.'

from __future__ import annotations

import collections
import dataclasses

from analyze_deps import classify_cached, decode_ctrl
from verify_barriers import depbar_le
from rsi_core.sass_text import depbar_drains, depbar_form

NOBAR = 7
MAX_ROUNDS = 16
# an S7 pad in _choose_index units: a stall on a hot row outweighs a few drains
_S7_CHARGE = 400

# roots whose write barrier drains at memory latency
_SLOW_W = frozenset("LDG LD LDL LDS LDSM LDC LDCU LDTM LDGSTS ATOM ATOMG "
                    "ATOMS ATOMCAS RED REDG REDUX S2R S2UR SHFL MATCH QSPC "
                    "B2R TEX TLD TLD4 TMML TXD TXQ LDGMC SYNCS USYNCS".split())
# readers whose operand read can trail issue a long way (MIO / TMA queues)
_SLOW_R = frozenset("LDG LD LDL STG ST STL LDS LDSM STS STSM LDGSTS ATOM "
                    "ATOMG ATOMS RED REDG UTMALDG UTMASTG UTMACCTL "
                    "UTMACMDFLUSH UTMAREDG UBLKCP UBLKPF UBLKL2CCTL STAS UTCHMMA UTCQMMA "
                    "UTCOMMA UTCIMMA UTCBAR UTCCP SYNCS USYNCS STTM "
                    "LDTM".split())
def _counted_depbar_indices(texts):
    """Indices named by a counted ``DEPBAR.LE SBn, k`` (k > 0, or a register, which
    may be any count), which an extra event could release early, so the repair never
    arms them.  A DEPBAR spelling the parser does not know may count any index."""
    out = set()
    for t in texts:
        f = depbar_form(t)
        if f is not None and not f.known:
            out.update(range(6))
        elif (le := depbar_le(t)) and le[1] != 0:
            out.add(le[0])
    return out


@dataclasses.dataclass
class RepairResult:
    """Outcome of one targeted repair attempt."""
    schedule: object  # KernelSchedule (barrier fields filled) or None
    accepted: bool  # passed the walk and the floors
    actions: list  # [(move, row, index, rule:kind)] applied
    rounds: int
    reason: str


class _Reach:
    """Reaching barrier set-sites per index over the CFG: which SETs may be
    outstanding when a row issues. A full wait kills them, a counted DEPBAR
    keeps them, and as in the verifier a guarded DEPBAR kills nothing and the
    ``{..}`` list of ``DEPBAR.LE SBn, k, {..}`` is not read, so the cost model
    sees no drain the acceptance walk does not."""

    def __init__(self, texts, addrs, metas, wrtdb, readb, watdb):
        from . import cfg as _cfg
        self.texts, self.metas = texts, metas
        # a snapshot: the caller arms rows while still asking for costs
        self.w, self.r, self.wat = list(wrtdb), list(readb), list(watdb)
        n = len(texts)
        self.site = {}  # (row, 'w'|'r') -> bit id
        self.site_of = []  # bit id -> (row, kind)
        for i in range(n):
            if wrtdb[i] != NOBAR:
                self.site[(i, "w")] = len(self.site_of)
                self.site_of.append((i, "w"))
            if readb[i] != NOBAR:
                self.site[(i, "r")] = len(self.site_of)
                self.site_of.append((i, "r"))
        self.drain = [0] * n  # indices fully drained at row i
        for i, t in enumerate(texts):
            m = watdb[i]
            if metas[i][3] == "DEPBAR":
                for d in depbar_drains(depbar_form(t)):
                    m |= 1 << d
            self.drain[i] = m
        self.g = _cfg.build_cfg(texts, addrs, metas)
        zero = (0,) * 6

        def transfer(b, st):
            s, e = self.g.blocks[b]
            for i in range(s, e):
                st = self._step(i, st)
            return st

        def join(incoming):
            acc = [0] * 6
            for _src, _k, v in incoming:
                for x in range(6):
                    acc[x] |= v[x]
            return tuple(acc)

        self.inb, _ = _cfg.run_dataflow(self.g, transfer, join, zero)

    def _step(self, i, st):
        dm = self.drain[i]
        if dm:
            st = tuple(0 if (dm >> x) & 1 else st[x] for x in range(6))
        w, r = self.w[i], self.r[i]
        if w != NOBAR or r != NOBAR:
            st = list(st)
            if w != NOBAR:
                st[w] |= 1 << self.site[(i, "w")]
            if r != NOBAR:
                st[r] |= 1 << self.site[(i, "r")]
            st = tuple(st)
        return st

    def before(self, row):
        """Per-index reaching set-site masks as ``row`` issues, before its waits."""
        b = self.g.block_of[row]
        s, _e = self.g.blocks[b]
        st = self.inb.get(b, (0,) * 6)
        for i in range(s, row):
            st = self._step(i, st)
        return st

    def cost(self, mask, exclude=()):
        c = 0
        for bit in _bits(mask):
            row, kind = self.site_of[bit]
            if row in exclude:
                continue
            root = self.metas[row][3]
            if kind == "w":
                c += 50 if root in _SLOW_W else 8
            else:
                c += 12 if root in _SLOW_R else 2
        return c


def _bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _choose_index(reach, row, kind, waits, banned, wrtdb, readb, watdb,
                  stalls):
    """The index for a new ``kind`` barrier on ``row`` cheapest to drain at
    ``waits``. One that would put a wait within a cycle of a same-index set
    (S7) is charged a pad, which the next round would otherwise need."""
    n = len(wrtdb)
    best = None
    for b in range(6):
        if b in banned:
            continue
        if kind == "r" and wrtdb[row] == b:
            continue
        if kind == "w" and readb[row] == b:
            continue
        c = 0
        for wrow in waits:
            c += reach.cost(reach.before(wrow)[b], exclude=(row,))
            p = wrow - 1
            if 0 <= p != row and stalls[p] < 2 \
                    and (wrtdb[p] == b or readb[p] == b):
                c += _S7_CHARGE
        # our set right before an existing wait on b is a fast wait too
        if row + 1 < n and (watdb[row + 1] >> b) & 1 and stalls[row] < 2:
            c += _S7_CHARGE
        # our set also delays later waits on b: charge its pending events lightly
        c += reach.cost(reach.before(row)[b]) // 4
        key = (c, b)
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def _edit_refusal(sched):
    """The Scheduler's edit-suspension stamp, read from its arch."""
    from .suspended import edit_refusal
    return edit_refusal(getattr(sched, "arch", None),
                        getattr(sched, "_suspended_grant", None))


def repair_plan(sched, texts, his, addrs, keep, *, max_rounds=MAX_ROUNDS):
    """Repair the kept plan of ``keep`` (scheduled with want_barriers=False)
    -> RepairResult. Its schedule keeps ``keep``'s stalls and yields (raised
    only by S7 pads); hazards and barrier_hazards are empty when accepted."""
    from .api import KernelSchedule, _Posture
    n = len(texts)
    if addrs is None:
        addrs = [16 * i for i in range(n)]
    if keep.hazards:
        return RepairResult(None, False, [], 0,
                            "stall-floor refusal on the kept plan: barrier "
                            "repair is not the fix for an under-spaced "
                            "dependency")
    ctl = [decode_ctrl(h) for h in his]
    wrtdb = [c[2] for c in ctl]
    readb = [c[3] for c in ctl]
    watdb = [c[4] for c in ctl]
    stalls = list(keep.stalls)
    ylds = list(keep.yields)
    metas = [classify_cached(t) for t in texts]
    banned = _counted_depbar_indices(texts)
    actions = []
    posture = getattr(sched, "posture", None)

    def walk():
        with _Posture(posture):
            return sched._bhaz_scan(texts, stalls, ylds, wrtdb, readb, watdb,
                                    addrs=addrs)

    bhaz = list(keep.barrier_hazards) or walk()
    rounds = 0
    reason = ""
    while bhaz and rounds < max_rounds:
        rounds += 1
        waits = collections.defaultdict(int)  # row -> bits to add
        arms = {}  # (row, kind) -> [wait rows]
        pads = []
        bad = []
        for h in bhaz:
            rk = "%s:%s" % (h.rule, h.kind)
            if h.rule in ("S1", "S4") and h.kind in ("raw", "waw", "war",
                                                      "exit-uniform") \
                    and 0 <= h.bar <= 5 and h.i >= 0:
                waits[h.i] |= 1 << h.bar
            elif h.rule == "S1" and h.kind in ("raw-nosb", "waw-nosb",
                                               "exit-uniform-nosb") \
                    and 0 <= h.j < n and h.i >= 0 \
                    and "unsb-overflow" not in (h.note or ""):
                if wrtdb[h.j] != NOBAR:
                    waits[h.i] |= 1 << wrtdb[h.j]
                else:
                    arms.setdefault((h.j, "w"), []).append(h.i)
            elif h.rule == "S4" and h.kind == "war-nosb" \
                    and 0 <= h.j < n and h.i >= 0 \
                    and "unsb-overflow" not in (h.note or ""):
                if readb[h.j] != NOBAR:
                    waits[h.i] |= 1 << readb[h.j]
                else:
                    arms.setdefault((h.j, "r"), []).append(h.i)
            elif h.rule == "S5" and h.kind == "missing-readb" and h.i >= 0:
                if readb[h.i] == NOBAR:
                    arms.setdefault((h.i, "r"), [])
            elif h.rule == "S6" and h.kind in ("token-not-waited",
                                               "token-past-bar") \
                    and 0 <= h.bar <= 5 and 0 <= h.j < n:
                waits[h.j] |= 1 << h.bar
            elif h.rule == "S7" and 0 <= h.j < h.i:
                pads.append((h.j, h.i))
            else:
                bad.append(rk)
        if bad:
            reason = ("no repair move for %s" %
                      ", ".join(sorted(set(bad))))
            break
        progress = False
        # built only when something needs an index: the dataflow is the cost
        reach = (_Reach(texts, addrs, metas, wrtdb, readb, watdb)
                 if any(((wrtdb if k == "w" else readb)[r] == NOBAR)
                        for r, k in arms) else None)
        for (row, kind), wrows in sorted(arms.items()):
            cur = wrtdb[row] if kind == "w" else readb[row]
            if cur != NOBAR:
                b = cur
            else:
                b = _choose_index(reach, row, kind, wrows, banned,
                                  wrtdb, readb, watdb, stalls)
                if b is None:
                    reason = "no free index for %s on row %d" % (kind, row)
                    break
                if kind == "w":
                    wrtdb[row] = b
                else:
                    readb[row] = b
                actions.append(("arm-" + kind, row, b, ""))
                progress = True
            for wr in wrows:
                waits[wr] |= 1 << b
        if reason:
            break
        for row, bits in sorted(waits.items()):
            new = bits & ~watdb[row]
            if new:
                watdb[row] |= new
                for b in _bits(new):
                    actions.append(("wait", row, b, ""))
                progress = True
        from .api import _pad_range
        for j, i in pads:
            if _pad_range(stalls, ylds, j, i):
                actions.append(("pad", i, -1, "S7"))
                progress = True
        if not progress:
            reason = "no progress (records: %s)" % ", ".join(
                sorted({"%s:%s" % (h.rule, h.kind) for h in bhaz}))
            break
        bhaz = walk()
    if bhaz:
        if not reason:
            reason = "round cap %d reached with %d record(s)" % (
                max_rounds, len(bhaz))
        return RepairResult(None, False, actions, rounds, reason)
    with _Posture(posture):
        floors = sched.verify(texts, his, stalls, ylds, addrs, metas=None,
                              wrtdb=wrtdb, readb=readb, watdb=watdb)
    ks = KernelSchedule(stalls=stalls, yields=ylds,
                        reuse_conflicts=keep.reuse_conflicts,
                        hazards=list(floors), wrtdb=wrtdb, readb=readb,
                        watdb=watdb, barrier_hazards=[],
                        barrier_cflow="repair",
                        guessed_rw=list(getattr(keep, "guessed_rw", []) or []),
                        edit_refusal=_edit_refusal(sched))
    if floors:
        return RepairResult(ks, False, actions, rounds,
                            "floor verify refused the repaired plan "
                            "(%d site(s))" % len(floors))
    return RepairResult(ks, True, actions, rounds,
                        "%d wait(s), %d barrier(s) armed, %d pad(s) in %d "
                        "round(s)" % (
                            sum(1 for a in actions if a[0] == "wait"),
                            sum(1 for a in actions if a[0].startswith("arm")),
                            sum(1 for a in actions if a[0] == "pad"),
                            rounds))

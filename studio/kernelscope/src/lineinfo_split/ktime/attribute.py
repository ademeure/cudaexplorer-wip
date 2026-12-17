"""ktime static producer attribution (docs/KTIME_PLAN.md D10): which earlier row armed the
scoreboard a wait point waits on, or which mbarrier arrive a try_wait waits for. Measured
wait plus named producer is the report's "what do I optimize" answer.

* ``sassflow._sb_deps`` gives the producer -> waiter edges, in program order: a producer in
  another block is marked with that basis, never promoted.
* ``hazards._wait_covering`` must answer ``("exact", row)`` for the point's own row;
  anything else is a named disagreement (:func:`cross_check_producers`).
* ``schedule.resolve_producer_rows`` records only fixed-latency producers (``wrtdb`` 7), the
  complement of the scoreboard model, so a scoreboard producer must never appear there.

An ``mbar_wait``'s producers are the arrive sites on the same mbarrier (D9), matched by
constant-propagated address, by address expression (noted), or by a defining chain over
kernel-invariant leaves. ``Producer.barrier`` is a scoreboard index; an arrive site carries
NO_BARRIER.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import Producer, add_note, row_ref, rows_list, rows_ref

__all__ = [
    "LAT_CLASSES", "VAR_LAT_CLASSES", "SLOW_CLASSES", "NO_BARRIER",
    "ADDR_RE", "MBAR_ROOTS", "lat_class", "pending_arms", "sb_wait_producers",
    "mbar_producers", "attribute_points", "cross_check_producers",
]

NO_BARRIER = -1


# Latency classes, coarse, by opcode root.

LAT_CLASSES = ("vmem", "smem", "const", "sreg", "mma", "tma", "sync",
               "alu", "other")

# D2's variable-latency classes: a wait on one of these is what ktime is for.
VAR_LAT_CLASSES = frozenset({"vmem", "smem", "mma", "tma", "sync"})
# Also variable latency but not in D2's list; they rank at half value (plan._SLOW_BONUS).
SLOW_CLASSES = frozenset({"const", "sreg"})

_VMEM_ROOTS = frozenset({
    "LDG", "STG", "LD", "ST", "LDL", "STL", "ULDG", "USTG",
    "ATOM", "ATOMG", "ATOMCAS", "RED", "REDG", "LDGMC"})
_SMEM_ROOTS = frozenset({
    "LDS", "STS", "LDSM", "STSM", "ATOMS", "LDSLK", "STSCUL", "UTCLDS"})
_CONST_ROOTS = frozenset({"LDC", "LDCU", "ULDC"})
# Variable-latency special-register reads. CS2R/CS2UR are fixed latency: plain ALU.
_SREG_ROOTS = frozenset({"S2R", "S2UR"})
# Every async copy (LDGSTS included) is "tma": the class name is a stable contract (palette,
# SQL), so the reply's evidence_note explains it rather than renaming.
_TMA_ROOTS = frozenset({
    "UTMALDG", "UTMASTG", "UTMACCTL", "UTMAPF", "UBLKCP", "LDGSTS",
    "UTCCP"})
_SYNC_ROOTS = frozenset({
    "BAR", "UCGABAR_WAIT", "UCGABAR_ARV", "SYNCS", "USYNCS", "ARRIVES",
    "DEPBAR",
    "LDGDEPBAR", "MEMBAR", "ERRBAR", "CGAERRBAR", "WARPSYNC", "BSYNC",
    "BSSY", "ELECT", "VOTE", "VOTEU", "MATCH", "SHFL", "REDUX"})
_ALU_ROOTS = frozenset({
    "IADD3", "IMAD", "IABS", "ISETP", "ICMP", "IMNMX", "LOP3", "PLOP3",
    "SHF", "SGXT", "BREV", "FLO", "POPC", "PRMT", "SEL", "MOV", "MOV32I",
    "LEA", "BMSK", "VABSDIFF", "P2R", "R2P", "R2UR", "UR2UP", "UP2UR",
    "FADD", "FMUL", "FFMA", "FSETP", "FSEL", "FMNMX", "FRND", "MUFU",
    "HADD2", "HMUL2", "HFMA2", "HSETP2", "HMNMX2",
    "DADD", "DMUL", "DFMA", "DSETP",
    "I2F", "F2I", "F2F", "I2I", "F2FP", "I2FP",
    "CS2R", "CS2UR", "UMOV", "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA",
    "UPRMT", "USEL", "UFLO", "UPOPC", "USGXT", "UISETP", "UIMNMX"})


def lat_class(root: str) -> str:
    """Coarse latency class of one opcode root (:data:`LAT_CLASSES`). ``const`` and ``sreg``
    join D2's seven because LDC/ULDC and S2R/S2UR are real scoreboard producers."""
    if not root:
        return "other"
    if "MMA" in root:
        return "mma"
    if root in _TMA_ROOTS or root.startswith("UTMA"):
        return "tma"
    if root in _SMEM_ROOTS:
        return "smem"
    if root in _VMEM_ROOTS:
        return "vmem"
    if root in _CONST_ROOTS:
        return "const"
    if root in _SREG_ROOTS:
        return "sreg"
    if root in _SYNC_ROOTS:
        return "sync"
    if root in _ALU_ROOTS:
        return "alu"
    return "other"


# Scoreboard producers.

def _producer(facts, row: int, barrier: int) -> Producer:
    return Producer(row=row, pc=facts.origin(row), text=facts.texts[row],
                    barrier=barrier, line=facts.lines[row],
                    lat_class=lat_class(facts.roots[row]))


def _arm_step(ctrl_row: Sequence[int], row: int, cur: set) -> set:
    """One row's effect on the pending ``(producer_row, barrier)`` arms: retire, then arm, as
    sassflow._sb_deps does. Barrier 6 is reserved, 7 means no scoreboard."""
    _stall, _y, wb, rb, wait, _reuse = ctrl_row
    if wait:
        cur = {(r, k) for (r, k) in cur if not ((wait >> k) & 1)}
    else:
        cur = set(cur)
    if wb < 6:
        cur.add((row, wb))
    if rb < 6:
        cur.add((row, rb))
    return cur


def pending_arms(facts) -> Dict[int, frozenset]:
    """Per block entry: the ``(row, barrier)`` arms that may be pending. ``_sb_deps`` is one
    program-order pass, so an arm made in a loop and waited after it looks producerless; this
    dataflow follows the back edges. The union join over-approximates, which is the safe
    direction: a named candidate beats silence."""
    from .plan import stall_modules
    cfgm = stall_modules("cfg")["cfg"]
    cfg = facts.cfg

    def transfer(b: int, pend: frozenset) -> frozenset:
        s, e = cfg.blocks[b]
        cur = set(pend)
        for i in range(s, e):
            cur = _arm_step(facts.ctrl[i], i, cur)
        return frozenset(cur)

    def join(incoming) -> frozenset:
        u: set = set()
        for _src, _kind, v in incoming:
            u |= v
        return frozenset(u)

    entry, _exitmap = cfgm.run_dataflow(cfg, transfer, join,
                                        init=frozenset())
    return entry


def _pending_before(facts, entry: Dict[int, frozenset], row: int) -> set:
    """Pending arms just before ``row`` (fold inside its own block)."""
    b = facts.cfg.block_of[row]
    s, _e = facts.cfg.blocks[b]
    cur = set(entry.get(b, frozenset()))
    for i in range(s, row):
        cur = _arm_step(facts.ctrl[i], i, cur)
    return cur


class _WaitIndex:
    """One function's sb edges by waiter row, and the pending arms before each wait row: each
    block folded once in row order. Per wait, a scan of every edge and a fold from its block's
    top cost O(waits x rows) (8 s of a 16k-row plan). ``wants``: {wait row: barriers its waits
    ask for}; a row keeps only those arms (the producers read no other)."""

    def __init__(self, facts, wants: Dict[int, set]):
        self.edges: Dict[int, list] = {}
        for e in facts.sb_edges:
            self.edges.setdefault(e[1], []).append(e)
        self.pending = pending_arms(facts)
        self.live: Dict[int, set] = {}
        by_block: Dict[int, list] = {}
        for r in sorted(wants):
            by_block.setdefault(facts.cfg.block_of[r], []).append(r)
        for b, rs in by_block.items():
            i = facts.cfg.blocks[b][0]
            cur = set(self.pending.get(b, frozenset()))
            for r in rs:
                while i < r:
                    cur = _arm_step(facts.ctrl[i], i, cur)
                    i += 1
                self.live[r] = {a for a in cur if a[1] in wants[r]}


# Why a producer in another block is a best match (:func:`cross_block_note`).
_CROSS_WHY = ("comes before the wait in program order, which suggests it feeds "
              "the wait but does not prove it (the producer is a best match)")
# Producers a grouped cross-block note names before "+N more".
CROSS_NAMED = 3


def _cross_ref(facts, p: int, w: int) -> str:
    return f"producer {row_ref(p)} (0x{facts.addrs[p]:x}) for the wait at {row_ref(w)}"


def cross_block_note(facts, pairs: Sequence[Tuple[int, int]]) -> Optional[str]:
    """One note for every ``(producer, wait)`` pair with the producer in another block (one per
    pair buried the rest: 212 on one kernel). Names the first CROSS_NAMED pairs and counts the
    others; each wait's own note keeps its pairs (:func:`cross_block_point_note`)."""
    pairs = sorted(dict.fromkeys(pairs), key=lambda pw: (pw[1], pw[0]))
    if not pairs:
        return None
    if len(pairs) == 1:
        p, w = pairs[0]
        return f"{_cross_ref(facts, p, w)} is in another block: it {_CROSS_WHY}"
    named = "; ".join(_cross_ref(facts, p, w) for p, w in pairs[:CROSS_NAMED])
    more = (f"; +{len(pairs) - CROSS_NAMED} more" if len(pairs) > CROSS_NAMED
            else "")
    return (f"{len(pairs)} wait producers are in another block than their wait: "
            f"each {_CROSS_WHY}, and each such wait's point note names its own. "
            f"They are {named}{more}")


def cross_block_point_note(facts, rows: Sequence[int]) -> str:
    """The clause a wait point's note carries for its producers in another block."""
    rows = sorted(set(rows))
    named = ", ".join(f"{row_ref(r)} (0x{facts.addrs[r]:x})" for r in rows)
    return (f"producer{'s' if len(rows) > 1 else ''} {named} in another block: "
            f"a best match, not proof")


def sb_wait_producers(facts, waiter_row: int, bits: Sequence[int],
                      pending: Optional[Dict[int, frozenset]] = None,
                      cross: Optional[List[Tuple[int, int]]] = None,
                      index: Optional[_WaitIndex] = None
                      ) -> Tuple[List[Producer], List[str]]:
    """Rows that set one of ``bits`` and reach ``waiter_row``: the ``_sb_deps`` edges (a
    producer in another block is reported with that basis in ``notes``), plus any arm
    :func:`pending_arms` finds that the one-pass scan lost, noted as such. A union, never a
    replacement. ``cross`` collects other-block pairs for one grouped note. ``index``: the
    edges and pending arms of every wait row, found once (attribute_points)."""
    want = set(bits)
    seen: Dict[Tuple[int, int], Producer] = {}
    notes: List[str] = []
    block_of = facts.cfg.block_of
    edges = facts.sb_edges if index is None else index.edges.get(waiter_row, ())
    for p, w, b in edges:
        if w != waiter_row or b not in want:
            continue
        key = (p, b)
        if key in seen:
            continue
        seen[key] = _producer(facts, p, b)
        if block_of[p] != block_of[waiter_row]:
            # The note names its wait: two waits of one producer once wrote it twice.
            if cross is not None:
                cross.append((p, waiter_row))
            else:
                notes.append(cross_block_note(facts, [(p, waiter_row)]))

    if index is not None:
        live = index.live[waiter_row]
    else:
        if pending is None:
            pending = pending_arms(facts)
        live = _pending_before(facts, pending, waiter_row)
    for p, b in sorted(live):
        if b not in want or (p, b) in seen:
            continue
        seen[(p, b)] = _producer(facts, p, b)
        notes.append(
            f"producer {row_ref(p)} (0x{facts.addrs[p]:x}) on barrier {b} for "
            f"the wait at {row_ref(waiter_row)} was found by the CFG dataflow: "
            "it arms the barrier on a path a scan in program order does not "
            "follow (an earlier loop iteration, or a branch around an earlier "
            "wait)")

    # Grouped SETs are concurrent producers, not CFG alternatives: export the proof apart from
    # the may-attribution. A read-scoreboard wait only releases sources, and a guarded or
    # non-dominating load may never run.
    from .plan import stall_modules
    cfgm = stall_modules("cfg")["cfg"]
    def unguarded(row):
        text = facts.texts[row].lstrip()
        return not text.startswith("@") or bool(re.match(r"@(?:U?PT)\s", text))

    for pr in seen.values():
        pr.write_completion = bool(
            facts.ctrl[pr.row][2] == pr.barrier
            and unguarded(pr.row) and unguarded(waiter_row)
            and pr.row < waiter_row
            and cfgm.dominates(facts.idoms, block_of[pr.row], block_of[waiter_row]))
    out = [seen[k] for k in sorted(seen)]
    if not out:
        notes.append(
            f"{row_ref(waiter_row)} waits on barrier(s) {sorted(want)} but "
            "neither the program-order scan nor the CFG dataflow finds a "
            "row that sets them; the mask is stale, or the arm is in code "
            "this function does not contain")
    return out, notes


# Mbarrier addresses and arrive sites (D9).

# An mbarrier address operand: ``[UR8]``, ``[UR8+0x10]``, ``[R4+0x8]``, and an R base plus a
# UR offset (``[R8+URZ+0xc018]``, ``[R7+UR4]``) as ptxas writes a register-held address on
# sm_90a+. Any other bracket stays unmatched. plan.py reads the same brackets.
ADDR_RE = re.compile(
    r"\[\s*(?P<base>U?R\d+|RZ|URZ)(?:\s*\+\s*(?P<ur>UR\d+|URZ))?"
    r"(?:\s*\+\s*(?P<imm>-?0x[0-9a-fA-F]+|-?\d+))?\s*\]")
_UR_NUM_RE = re.compile(r"^UR(\d+)$")


@dataclass(frozen=True)
class MbarAddr:
    """One mbarrier address operand, as written and (maybe) as a value."""
    # The address registers ("UR8", "R4", "R7+UR4"; a zero URZ offset dropped), or None.
    base: Optional[str]
    imm: int
    const: Optional[int]  # base's propagated constant + imm
    text: str  # the bracket exactly as nvdisasm wrote it
    # Each base register's propagated constant (an R is never known): rows whose same register
    # holds two different known values are two addresses.
    vals: Tuple[Optional[int], ...] = ()

    def family(self, other: "MbarAddr") -> Optional[str]:
        """How this address matches ``other``: "constant" (both propagate and agree),
        "expression" (same registers and immediate, none known to differ), or None."""
        if self.const is not None and other.const is not None:
            return "constant" if self.const == other.const else None
        if self.base is not None and self.base == other.base \
                and self.imm == other.imm:
            if any(a is not None and b is not None and a != b
                   for a, b in zip(self.vals, other.vals)):
                return None
            return "expression"
        return None


def _reg_val(reg: str, ur_const: Dict[int, Any]) -> Optional[int]:
    """The propagated constant of one address register, or None."""
    if reg in ("RZ", "URZ"):
        return 0
    um = _UR_NUM_RE.match(reg)
    if um is None:
        return None  # an R register: never known
    v = ur_const.get(int(um.group(1)))
    return v if isinstance(v, int) else None


def _parse_addr(text: str, ur_const: Dict[int, Any]) -> Optional[MbarAddr]:
    m = ADDR_RE.search(text)
    if m is None:
        return None
    base = m.group("base")
    ur = m.group("ur")
    if ur is not None and base.startswith("U"):
        return None  # [URa+URb]: not an mbarrier form
    regs = [base] if ur in (None, "URZ") else [base, ur]
    imm = int(m.group("imm"), 0) if m.group("imm") else 0
    vals = tuple(_reg_val(r, ur_const) for r in regs)
    const: Optional[int] = None
    if all(v is not None for v in vals):
        const = sum(vals) + imm
    return MbarAddr(base="+".join(regs), imm=imm, const=const,
                    text=m.group(0), vals=vals)


def _ur_block_states(facts) -> List[Dict[int, Any]]:
    """Per block entry: each UR's known constant, with inline_sass.matcher's transfer and meet
    (one model for both), over the CFG of record. Refuses when the fixpoint does not settle:
    a stale state would bind an arrive to the wrong mbarrier."""
    from ..inline_sass import matcher as M
    from .model import KtimeError

    cfg = facts.cfg
    nb = len(cfg.blocks)
    states: List[Dict[int, Any]] = [{} for _ in range(nb)]
    outs: List[Optional[Dict[int, Any]]] = [None] * nb
    entries = set(cfg.entries)

    def run(b: int) -> Dict[int, Any]:
        s, e = cfg.blocks[b]
        st = dict(states[b])
        for i in range(s, e):
            st = M.ur_const_transfer(st, facts.texts[i])
        return st

    for passes in range(1, M.UR_CONST_MAX_PASSES + 1):
        changed = False
        for b in cfg.rpo:
            incoming = [outs[p] for p, _k in cfg.pred[b]
                        if outs[p] is not None]
            new = {} if (b in entries or not incoming) else incoming[0]
            for other in incoming[1:]:
                new = M.ur_const_meet(new, other)
            if b not in entries and incoming and new != states[b]:
                states[b] = dict(new)
                changed = True
            o = run(b)
            if outs[b] != o:
                outs[b] = o
                changed = True
        if not changed:
            return states
    raise KtimeError(
        "ktime_cfg_unresolved",
        f"function {facts.function!r}: the UR constant fixpoint did not "
        f"settle in {M.UR_CONST_MAX_PASSES} passes, so an mbarrier "
        "address cannot be resolved. Fix: report this function — real "
        "ptxas output settles in about the loop-nesting depth",
        detail={"function": facts.function})


def _ur_at(facts, states: List[Dict[int, Any]], row: int) -> Dict[int, Any]:
    """UR constants on entry to ``row`` (fold inside its block)."""
    from ..inline_sass import matcher as M
    b = facts.cfg.block_of[row]
    s, _e = facts.cfg.blocks[b]
    st = dict(states[b])
    for i in range(s, row):
        st = M.ur_const_transfer(st, facts.texts[i])
    return st


# D9's third match, the defining chain: a register-held address is usually a different
# register at the arrive and the wait, so neither family matches it. Each address is
# evaluated symbolically over its reaching definitions down to kernel-invariant leaves
# (immediates, RZ, constant-bank words, SR_TID/SR_CTAID/shared-window registers), as a linear
# form mod 2^32 over the integer ops ptxas builds addresses with; pure bit ops become opaque
# atoms. Equal forms over invariant leaves are one mbarrier. Anything else (a load, a
# loop-carried value, differing definitions, a call, an unknown guard) is unknown and matches
# nothing.

_M32 = 0xFFFFFFFF
_INV_SR_RE = re.compile(
    r"^(?:SR_TID|SR_CTAID|SR_NTID|SR_NCTAID)(?:\.[XYZ])?$|^SR_LANEID$"
    r"|^SR_CgaCtaId$|^SR_CgaSize$|^SR_SWINHI$|^SR_SWINLO$|^SRZ$")
_CBANK_RE = re.compile(r"^c\[(0x[0-9a-fA-F]+)\]\[(0x[0-9a-fA-F]+)\]$")
_IMM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
_REG_RE = re.compile(r"^(U?R)(\d+|Z)$")
_PRED_RE = re.compile(r"^!?U?P(?:\d+|T)$")
# Pure bit ops whose result depends on their operands only.
_OPAQUE_PURE = frozenset({"LOP3", "ULOP3", "PRMT", "UPRMT", "SGXT", "USGXT",
                          "BMSK", "UBMSK", "SHF", "USHF"})


class _Unk:
    __slots__ = ()

    def __repr__(self):
        return "UNKNOWN"


UNKNOWN_VAL = _Unk()


def _lin(const=0, terms=()):
    """A linear form: (const, frozenset((atom, coeff), ...)) mod 2^32."""
    acc: Dict[Any, int] = {}
    for a, c in terms:
        acc[a] = (acc.get(a, 0) + c) & _M32
    return (const & _M32, frozenset((a, c) for a, c in acc.items() if c))


def _add(*vals):
    terms = []
    const = 0
    for v in vals:
        const += v[0]
        terms.extend(v[1])
    return _lin(const, terms)


def _scale(v, k):
    return _lin(v[0] * k, [(a, c * k) for a, c in v[1]])


def _const_of(v) -> Optional[int]:
    return v[0] if not v[1] else None


def _atom(key):
    return _lin(0, [(key, 1)])


# Leaves that differ between a warp's lanes.
_LANE_SR = ("SR_TID", "SR_LANEID")


def _lane_varying(v) -> bool:
    def walk(key):
        if key[0] == "sr":
            return key[1].startswith(_LANE_SR)
        if key[0] == "op":
            return any(not isinstance(o, str) and any(walk(a) for a, _c in o[1])
                       for o in key[2])
        return False
    return any(walk(a) for a, _c in v[1])


class _Chain:
    """Symbolic values of registers over one function's reaching defs."""

    def __init__(self, facts):
        self.f = facts
        self.memo: Dict[Tuple[int, str], Any] = {}
        self.busy: set = set()
        self.ins: Dict[str, Dict[int, frozenset]] = {}
        self._lh: Optional[List[Optional[int]]] = None
        self.setctaid = any(r.startswith("SETCTAID") for r in facts.roots)

    def _clobbers(self, i: int) -> bool:
        """A call or return may write any register: nothing is known across it."""
        return self.f.roots[i] in ("CALL", "RET")

    def _writes(self, i: int, reg: str) -> bool:
        metas = getattr(self.f, "metas", None)
        if metas is not None:
            return reg in metas[i][1]
        return False

    def _scan(self, reg: str, lo: int, hi: int):
        """Defs of ``reg`` reaching the end of rows ``lo..hi-1``: ``(defs, passes)``. A guarded
        writer adds itself and the scan goes on; an unconditional one or a call ends it."""
        from rsi_core.sass_text import guard_may_skip, never_runs
        out = set()
        for i in range(hi - 1, lo - 1, -1):
            if self._clobbers(i):
                out.add("clobber")
                return out, False
            if self._writes(i, reg):
                t = self.f.texts[i]
                if never_runs(t):
                    continue
                out.add(i)
                if not guard_may_skip(t):
                    return out, False
        return out, True

    def _loop_of(self, row: int) -> Optional[int]:
        """The first row of ``row``'s innermost natural loop header."""
        lh = getattr(self.f, "loop_header_row", None)
        if lh is None:
            if self._lh is None:
                from . import plan as _plan
                cfgm = _plan.cfg_module()
                cfg = self.f.cfg
                bodies = _plan.loop_bodies(cfgm, cfg, None)
                self._lh, _d = _plan._loop_facts(cfg, len(self.f.texts),
                                                 bodies)
            lh = self._lh
        return lh[row]

    def same_instance(self, regs, a: int, b: int) -> bool:
        """Do rows ``a`` and ``b`` read each of ``regs`` from the same definitions, run once on
        the way to both (outside every loop, or in both rows' innermost loop)?"""
        for r in regs:
            da, db = self.defs_at(r, a), self.defs_at(r, b)
            if da != db:
                return False
            for d in da:
                if r in ("RZ", "URZ") or d in ("zero", "entry"):
                    continue  # one value per thread
                if isinstance(d, str):
                    return False  # a call clobbered it
                ld = self._loop_of(d)
                if ld is not None and not (self._loop_of(a) == ld ==
                                           self._loop_of(b)):
                    return False
        return True

    def defs_at(self, reg: str, row: int) -> frozenset:
        """Every definition of ``reg`` that may reach ``row`` (or "entry" / "clobber")."""
        if reg in ("RZ", "URZ"):
            return frozenset({"zero"})
        cfg = self.f.cfg
        b = cfg.block_of[row]
        s0, _e = cfg.blocks[b]
        got, passes = self._scan(reg, s0, row)
        if passes:
            got |= self._reach(reg)[b]
        return frozenset(got)

    def value_at(self, reg: str, row: int):
        """``reg``'s value on entry to ``row``: the merge of every reaching definition."""
        if reg in ("RZ", "URZ"):
            return _lin(0)
        return self._merge(self.defs_at(reg, row), reg)

    def _merge(self, defs, reg: str):
        out = None
        for d in sorted(defs, key=lambda x: (isinstance(x, str), str(x))):
            if isinstance(d, str):  # "entry" / "clobber"
                return UNKNOWN_VAL
            v = self._def_value(d, reg)
            if v is UNKNOWN_VAL or (out is not None and v != out):
                return UNKNOWN_VAL
            out = v
        return UNKNOWN_VAL if out is None else out

    def _reach(self, reg: str) -> Dict[int, frozenset]:
        """Reaching definitions of ``reg`` per block entry: def rows, "entry" or "clobber"."""
        got = self.ins.get(reg)
        if got is not None:
            return got
        cfg = self.f.cfg
        nb = len(cfg.blocks)
        entries = set(cfg.entries)
        gen: Dict[int, frozenset] = {}
        passes: Dict[int, bool] = {}
        for b in range(nb):
            s0, e = cfg.blocks[b]
            g, ps = self._scan(reg, s0, e)
            gen[b], passes[b] = frozenset(g), ps
        ins: Dict[int, frozenset] = {b: frozenset() for b in range(nb)}
        order = list(cfg.rpo) + [x for x in range(nb)
                                 if x not in set(cfg.rpo)]
        changed = True
        while changed:
            changed = False
            for b in order:
                edges = cfg.pred.get(b, []) if isinstance(cfg.pred, dict) \
                    else cfg.pred[b]
                acc = set(ins[b])
                if b in entries or not edges:
                    acc.add("entry")
                for p, k in edges:
                    if k == "call":
                        acc.add("entry")
                        continue
                    acc |= gen[p]
                    if passes[p]:
                        acc |= ins[p]
                if acc != ins[b]:
                    ins[b] = frozenset(acc)
                    changed = True
        self.ins[reg] = ins
        return ins

    def _def_value(self, i: int, reg: str):
        key = (i, reg)
        if key in self.memo:
            return self.memo[key]
        if key in self.busy:
            return UNKNOWN_VAL
        self.busy.add(key)
        try:
            # A guarded def's value is what it writes when it runs; defs_at keeps the rest.
            v = self._interp(i, reg)
        finally:
            self.busy.discard(key)
        self.memo[key] = v
        return v

    def _operand(self, tok: str, i: int):
        t = tok.strip()
        if t.endswith(".reuse"):
            t = t[:-len(".reuse")]
        neg = t.startswith("-")
        if neg:
            t = t[1:]
        if t.startswith(("~", "|", "!")):
            return UNKNOWN_VAL
        if _IMM_RE.match(t):
            v = _lin(int(t, 0))
        elif _REG_RE.match(t):
            v = self.value_at(t, i)
        else:
            m = _CBANK_RE.match(t)
            if m is None:
                return UNKNOWN_VAL
            v = _atom(("c", int(m.group(1), 16), int(m.group(2), 16)))
        if v is UNKNOWN_VAL:
            return v
        return _scale(v, -1) if neg else v

    def _interp(self, i: int, reg: str):
        text = self.f.texts[i].strip().rstrip(";").strip()
        if text.startswith("@"):
            text = text.split(None, 1)[1] if " " in text else ""
        parts = text.split(None, 1)
        if not parts:
            return UNKNOWN_VAL
        opc = parts[0]
        ops = [o.strip() for o in parts[1].split(",")] \
            if len(parts) > 1 else []
        root, mods = opc.split(".")[0], opc.split(".")[1:]
        if root in ("MOV", "UMOV") and mods == ["64"] and len(ops) == 2:
            # A register-pair copy (MOV.64 R2, UR8): each half is the source's matching half.
            d, src = _REG_RE.match(ops[0]), _REG_RE.match(ops[1].strip())
            if d is None or src is None or "Z" in (d.group(2),
                                                   src.group(2)):
                return UNKNOWN_VAL
            k = int(reg[len(d.group(1)):]) - int(d.group(2)) \
                if reg.startswith(d.group(1)) and \
                reg[len(d.group(1)):].isdigit() else -1
            if k not in (0, 1):
                return UNKNOWN_VAL
            return self.value_at(
                f"{src.group(1)}{int(src.group(2)) + k}", i)
        if not ops or ops[0].split(".")[0] != reg:
            return UNKNOWN_VAL  # not its (only) dest
        if mods == ["64"] and root in ("IADD3", "UIADD3", "IADD", "UIADD"):
            # A 64-bit add: its low half is the sum of the low halves; the high half is unknown.
            lo = [o for o in ops[1:] if not _PRED_RE.match(o)]
            if len(lo) != (3 if root.endswith("3") else 2):
                return UNKNOWN_VAL
            vs = [self._operand(o, i) for o in lo]
            if any(v is UNKNOWN_VAL for v in vs):
                return UNKNOWN_VAL
            return _add(*vs)
        if any(m in ("64", "WIDE", "HI", "X", "128") for m in mods) \
                or ops[0] != reg and not ops[0].endswith(".reuse"):
            return UNKNOWN_VAL  # a pair or high-half write
        srcs = ops[1:]
        # Carry-out predicate dests after the register dest leave the low 32 bits as computed.
        while srcs and _PRED_RE.match(srcs[0]) and root in (
                "IADD3", "UIADD3", "LEA", "ULEA"):
            srcs = srcs[1:]
        ev = [None] * len(srcs)

        def val(k):
            if ev[k] is None:
                ev[k] = self._operand(srcs[k], i)
            return ev[k]

        def all_known(n):
            return len(srcs) >= n and all(
                val(k) is not UNKNOWN_VAL for k in range(n))

        if root in ("MOV", "UMOV") and len(srcs) == 1:
            return val(0)
        if root == "R2UR" and not mods and len(srcs) == 1:
            # R2UR reads the first active lane: identity only for a warp-uniform source.
            v = val(0)
            if v is UNKNOWN_VAL or _lane_varying(v):
                return UNKNOWN_VAL
            return v
        if root in ("IMAD",) and len(srcs) == 3 and all_known(3) and \
                set(mods) <= {"MOV", "U32", "IADD", "SHL"}:
            a, b, c = val(0), val(1), val(2)
            ka, kb = _const_of(a), _const_of(b)
            if ka is not None:
                return _add(_scale(b, ka), c)
            if kb is not None:
                return _add(_scale(a, kb), c)
            return UNKNOWN_VAL
        if root in ("IADD3", "UIADD3") and not mods and all_known(3):
            return _add(val(0), val(1), val(2))
        if root in ("IADD", "UIADD") and not mods and len(srcs) == 2 \
                and all_known(2):
            return _add(val(0), val(1))
        if root in ("VIADD", "UVIADD") and not mods and len(srcs) == 2 \
                and all_known(2):
            return _add(val(0), val(1))
        if root in ("LEA", "ULEA") and not mods and len(srcs) == 3 \
                and all_known(3):
            k = _const_of(val(2))
            if k is None or not 0 <= k < 32:
                return UNKNOWN_VAL
            return _add(_scale(val(0), 1 << k), val(1))
        if root in ("SHF", "USHF") and mods[:2] == ["L", "U32"] \
                and len(mods) == 2 and len(srcs) == 3 and all_known(3) \
                and _const_of(val(2)) == 0:
            k = _const_of(val(1))
            if k is None or not 0 <= k < 32:
                return UNKNOWN_VAL
            return _scale(val(0), 1 << k)
        if root in ("LDC", "ULDC", "LDCU") and not mods and len(srcs) == 1:
            return self._operand(srcs[0], i)
        if root in ("S2R", "S2UR", "CS2R") and len(srcs) == 1 and \
                (root != "CS2R" or mods == ["32"]) and \
                _INV_SR_RE.match(srcs[0]):
            if srcs[0].startswith("SR_CTAID") and self.setctaid:
                return UNKNOWN_VAL  # SETCTAID rewrites it
            return _atom(("sr", srcs[0]))
        if root in _OPAQUE_PURE:
            key = []
            for k, o in enumerate(srcs):
                if _PRED_RE.match(o):
                    if o.lstrip("!") not in ("PT", "UPT"):
                        return UNKNOWN_VAL
                    key.append(o)
                    continue
                v = val(k)
                if v is UNKNOWN_VAL:
                    return UNKNOWN_VAL
                key.append(v)
            return _atom(("op", opc, tuple(key)))
        return UNKNOWN_VAL

    def address(self, row: int, addr: "MbarAddr"):
        """The full address value of ``addr`` at ``row``, or UNKNOWN."""
        if addr.base is None:
            return UNKNOWN_VAL
        parts = [self.value_at(r, row) for r in addr.base.split("+")]
        if any(v is UNKNOWN_VAL for v in parts):
            return UNKNOWN_VAL
        return _add(*parts, _lin(addr.imm))


# The mbarrier op roots: SYNCS and its uniform twin USYNCS.
MBAR_ROOTS = frozenset({"SYNCS", "USYNCS"})


def _is_arrive(root: str, text: str) -> bool:
    """An mbarrier arrive, expect_tx or complete_tx site (D9): SYNCS.ARRIVE*, SYNCS.RED*,
    ARRIVES.* (LDGSTS), or UTCBAR (tcgen05.commit) except .MULTICAST, which may arrive
    elsewhere. SYNCS.EXCH (init) releases no waiter."""
    if root == "ARRIVES":
        return True
    if root == "UTCBAR":
        return ".MULTICAST" not in text
    if root not in MBAR_ROOTS:
        return False
    return ".ARRIVE" in text or ".RED" in text


def mbar_producers(facts, try_row: int,
                   states: Optional[List[Dict[int, Any]]] = None
                   ) -> Tuple[List[Producer], List[str]]:
    """Arrive sites on the same mbarrier as ``try_row``'s TRYWAIT -> ``(producers, notes)``,
    each carrying NO_BARRIER."""
    if states is None:
        states = _ur_block_states(facts)
    here = _parse_addr(facts.texts[try_row], _ur_at(facts, states, try_row))
    notes: List[str] = []
    if here is None:
        notes.append(
            f"{row_ref(try_row)}: the TRYWAIT has no readable address operand "
            f"({facts.texts[try_row]!r}), so no arrive site can be matched")
        return [], notes
    out: List[Producer] = []
    bases: Dict[str, int] = {}
    chain: Optional[_Chain] = None
    here_val: Any = None
    commits: List[int] = []
    for i, root in enumerate(facts.roots):
        if i == try_row or not _is_arrive(root, facts.texts[i]):
            continue
        there = _parse_addr(facts.texts[i], _ur_at(facts, states, i))
        if there is None:
            continue
        how = here.family(there)
        if chain is None and how != "constant":
            chain = _Chain(facts)
            here_val = chain.address(try_row, here)
        if how == "expression":
            # The same register text is one address only if the same definitions reach both
            # rows and each is the same instance (a loop def shares both rows' innermost
            # loop); a proof that the values differ wins, and the chain may still prove it.
            there_val = chain.address(i, there)
            if here_val is not UNKNOWN_VAL and \
                    there_val is not UNKNOWN_VAL and there_val != here_val:
                continue
            if not chain.same_instance(here.base.split("+"), try_row, i):
                how = None
        if how is None:
            if here_val is UNKNOWN_VAL:
                continue
            if chain.address(i, there) != here_val:
                continue
            how = "chain"
        bases[how] = bases.get(how, 0) + 1
        if root == "UTCBAR":
            commits.append(i)
        out.append(Producer(
            row=i, pc=facts.origin(i), text=facts.texts[i],
            barrier=NO_BARRIER, line=facts.lines[i],
            lat_class=lat_class(root)))
    if not out:
        notes.append(
            f"{row_ref(try_row)}: no SYNCS.ARRIVE / expect_tx / ARRIVES / "
            f"tcgen05.commit site in this function provably writes mbarrier "
            f"{here.text}; the arrive is in another kernel or a device "
            "function, or its address is not provably this one (a stage "
            "index, a loaded or loop-carried value)")
        return out, notes
    if commits:
        notes.append(
            f"{row_ref(try_row)}: {rows_list(commits)} "
            f"{'is a' if len(commits) == 1 else 'are'} tensor commit"
            f"{'' if len(commits) == 1 else 's'} (tcgen05.commit, UTCBAR): "
            "the tensor pipe arrives when the MMAs before it complete")
    if "chain" in bases:
        notes.append(
            f"{row_ref(try_row)}: {bases['chain']} arrive site(s) of mbarrier "
            f"{here.text} were matched on the address's defining chain: the "
            "same invariant sources (constant bank, thread-fixed special "
            "registers, immediates) and the same arithmetic")
    if "constant" not in bases and "chain" not in bases:
        notes.append(
            f"{row_ref(try_row)}: mbarrier {here.text} did not propagate to a "
            f"constant, so its {len(out)} arrive site(s) were matched on "
            "the address EXPRESSION (same UR, same immediate), not on a "
            "value")
    return out, notes


# The stage.

def _trywait_row(facts, span: Tuple[int, int]) -> Optional[int]:
    lo, hi = span
    for i in range(lo, hi + 1):
        if facts.roots[i] in MBAR_ROOTS and ".TRYWAIT" in facts.texts[i]:
            return i
    return None


def wait_row_of(facts, point) -> Optional[int]:
    """The row whose wait mask a point measures: the point row, or for ``mbar_wait`` (whose
    row is the loop head, D9) the TRYWAIT inside the span."""
    if point.kind == "mbar_wait" and point.span is not None:
        return _trywait_row(facts, point.span)
    return point.row


def attribute_points(facts, points) -> List[str]:
    """Fill ``Point.producers`` for every wait point in place; returns notes, each naming a row
    and why the answer is weaker than exact."""
    notes: List[str] = []
    cross: List[Tuple[int, int]] = []
    states: Optional[List[Dict[int, Any]]] = None
    index: Optional[_WaitIndex] = None

    points = list(points)  # read twice: the wait index needs every wait row first

    def wait_index() -> _WaitIndex:
        nonlocal index
        if index is None:
            wants: Dict[int, set] = {}
            for q in points:
                if q.wait_bits and q.kind in ("mbar_wait", "sb_wait", "bar"):
                    r = wait_row_of(facts, q) if q.kind == "mbar_wait" else q.row
                    if r is not None:
                        wants.setdefault(r, set()).update(q.wait_bits)
            index = _WaitIndex(facts, wants)
        return index
    for p in points:
        before = len(cross)
        if p.kind == "mbar_wait":
            if states is None:
                states = _ur_block_states(facts)
            tw = wait_row_of(facts, p)
            if tw is None:
                notes.append(
                    f"point at {row_ref(p.row)}: no TRYWAIT row inside span "
                    f"{rows_ref(*p.span)}; the span was built wrong")
                continue
            prods, ns = mbar_producers(facts, tw, states)
            notes.extend(ns)
            if p.wait_bits:
                sb, ns2 = sb_wait_producers(facts, tw, p.wait_bits, cross=cross,
                                            index=wait_index())
                prods.extend(sb)
                notes.extend(ns2)
            p.producers = prods
        elif p.kind in ("sb_wait", "bar") and p.wait_bits:
            prods, ns = sb_wait_producers(facts, p.row, p.wait_bits, cross=cross,
                                          index=wait_index())
            p.producers = prods
            notes.extend(ns)
        if len(cross) > before:
            # The best-match fact on the wait itself, for every pair the grouped note counts.
            p.note = add_note(p.note, cross_block_point_note(
                facts, [r for r, _w in cross[before:]]))
    grouped = cross_block_note(facts, cross)
    return ([grouped] if grouped else []) + notes


# Cross-checks: the gates that can fail.

def cross_check_producers(facts, points) -> List[str]:
    """Check the attribution against two independent models; returns disagreements (empty: they
    agree) and never rewrites an answer.

    1. ``hazards._wait_covering`` must answer ``("exact", waiter_row)`` for the point row.
    2. The producer's own control word must arm the barrier the edge names.
    3. ``schedule.resolve_producer_rows`` covers only rows the scoreboard model does not, so a
       row it lists must be barrier-free on that side under our decode, and a write-barrier
       producer of ours never one of its RAW/WAW rows. Without the checkout this is reported
       as skipped, never as a pass."""
    from ..hazards import _wait_covering

    out: List[str] = []
    for p in points:
        row = wait_row_of(facts, p)
        if row is None:
            continue
        for pr in p.producers:
            if pr.barrier == NO_BARRIER:
                continue
            how, where = _wait_covering(facts.sb_edges, facts.ctrl,
                                        facts.cfg, pr.row, row, pr.barrier)
            if how != "exact" or where != row:
                out.append(
                    f"point {p.pid} ({row_ref(row)}): producer {row_ref(pr.row)} on "
                    f"barrier {pr.barrier} is covered {how!r} at "
                    f"{row_ref(where) if isinstance(where, int) else repr(where)}, "
                    f"but the waiter's own mask should make it 'exact' at "
                    f"{row_ref(row)}")
            wb, rb = facts.ctrl[pr.row][2], facts.ctrl[pr.row][3]
            if pr.barrier not in (wb, rb):
                out.append(
                    f"point {p.pid} ({row_ref(row)}): producer {row_ref(pr.row)} is "
                    f"credited with barrier {pr.barrier}, but its own "
                    f"control word arms wb={wb} rb={rb} (7 = none). The "
                    "edge list and the decoded control words disagree")

    out.extend(_check_against_replay(facts, points))
    return out


# Replay keys whose producer must be free of a write barrier.
_WRITE_SIDE = ("raw", "waw", "raw-loop")


def _check_against_replay(facts, points) -> List[str]:
    """Check 3 of :func:`cross_check_producers`: the engine replay."""
    from ..schedule import resolve_producer_rows
    # Deferred: plan.py imports this module and owns the one seam to tools/stall.
    from .plan import KtimeUnavailable, stall_modules

    try:
        mods = stall_modules("verify_schedule", "mine_floors_strict", "analyze_deps")
    except KtimeUnavailable as e:
        return [f"replay cross-check SKIPPED (not run, not passed): {e}"]
    vs = mods["verify_schedule"]
    mf = mods["mine_floors_strict"]

    texts = facts.texts
    stalls = [c[0] for c in facts.ctrl]
    wrs = [c[2] for c in facts.ctrl]
    rds = [c[3] for c in facts.ctrl]
    fsigs = [mf.full_sig(t) for t in texts]
    res = resolve_producer_rows(
        texts, facts.addrs, stalls, wrs, rds, facts.metas, fsigs,
        branches=vs.BRANCHES, tgt_re=mods["analyze_deps"].BRANCH_TGT_RE)

    row_of = {a: i for i, a in enumerate(facts.addrs)}
    out: List[str] = []
    write_side_rows: set = set()
    for (kind, _consumer, reg), (paddr, _sig, _spacing) in res.items():
        prow = row_of.get(paddr)
        if prow is None:
            out.append(
                f"engine replay names producer address 0x{paddr:x}, which "
                "is not an instruction boundary of this function")
            continue
        if kind in _WRITE_SIDE:
            write_side_rows.add(prow)
            if facts.ctrl[prow][2] != 7:
                out.append(
                    f"engine replay lists {row_ref(prow)} (0x{paddr:x}) as a "
                    f"{kind} producer of {reg}, which it does only when the "
                    f"producer's wrtdb is 7, but our decode reads wb="
                    f"{facts.ctrl[prow][2]}. The two control-word decodes "
                    "disagree")
        elif kind == "war" and facts.ctrl[prow][3] != 7:
            out.append(
                f"engine replay lists {row_ref(prow)} (0x{paddr:x}) as a war "
                f"producer of {reg}, which it does only when the producer's "
                f"readb is 7, but our decode reads rb="
                f"{facts.ctrl[prow][3]}. The two control-word decodes "
                "disagree")

    for p in points:
        for pr in p.producers:
            if pr.barrier == NO_BARRIER:
                continue
            if facts.ctrl[pr.row][2] != pr.barrier:
                continue  # attributed through the read barrier
            if pr.row in write_side_rows:
                out.append(
                    f"point {p.pid}: {row_ref(pr.row)} (0x{facts.addrs[pr.row]:x})"
                    f" is attributed through its WRITE barrier {pr.barrier}, "
                    "but the engine replay lists it as a RAW/WAW producer, "
                    "which it does only for rows whose wrtdb is 7")
    return out

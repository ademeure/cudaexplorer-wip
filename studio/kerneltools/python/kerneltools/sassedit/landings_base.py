"""The edited program one ``landings_by_addr`` call reads, and the row shapes its proofs match."""
from __future__ import annotations

import dataclasses
import functools
import inspect
import itertools
import re

# no path falls through these when unguarded
_END_ROOTS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "RET", "KILL"))


def _shape(texts: list, k) -> str:
    if k is None or not 0 <= k < len(texts):
        return "row %s" % k
    return "row %d `%s`" % (k, (texts[k] or "").split(";", 1)[0].strip())


# rows whose edit may change control: transfers, calls, barrier arm/wait/reload/break, collective bounds,
# return pcs
_CONTROL_ROOTS = _END_ROOTS | frozenset((
    "CALL", "CALLU", "CALLA", "JCAL", "BSSY", "BSYNC", "BMOV", "BREAK", "WARPSYNC",
    "ENDCOLLECTIVE", "LEPC", "BPT", "RTT",
    # deleting a block barrier may release threads a count derived from the index hung
    "BAR"))


# an unguarded BAR with immediate id and count only adds synchronization
_BAR_FIXED = re.compile(r"^BAR(?:\.\w+)*\s+(?:0x[0-9a-fA-F]+|\d+)"
                        r"(?:\s*,\s*(?:0x[0-9a-fA-F]+|\d+|RZ))?$")


# ptxas's lowering of inline SASS's clock-marker loop tail (inline_sass/rewrite.py ``LOOP_TAIL``); a
# deleted loop is admitted only in exactly this shape
_MARKER_MASK = 3


_MARKER_TAIL = (
    re.compile(r"^(?:CS2UR\.32|S2UR)\s+(?P<ur>UR\d+)\s*,\s*SR_CLOCKLO$"),
    re.compile(r"^ULOP3\.LUT\s+(?P<up>UP[0-6])\s*,\s*URZ\s*,\s*(?P<ur>UR\d+)\s*,\s*"
               r"0x%x\s*,\s*URZ\s*,\s*0xc0\s*,\s*!UPT$" % _MARKER_MASK),
    re.compile(r"^(?:BRA\.U\s+(?P<up>UP[0-6])\s*,|@(?P<gup>UP[0-6])\s+BRA)\s+-0x[0-9a-fA-F]+$"),
)


# the copy's table load immediate is the original's + S
_TABLE_LOAD = re.compile(r"^\s*(?:@!?U?P[0-6]\s+)?(LDCU?(?:\.\w+)*\s+U?R\d+\s*,\s*"
                         r"c\[0x2\]\[[^\]]*?)(?:\+(0x[0-9a-fA-F]+))?(\]\s*);?\s*$")


_PLAIN_COPY = re.compile(r"^\s*(?:MOV(?:\.\w+)*\s+(R\d+)\s*,\s*(R\d+)"
                         r"|IMAD\.MOV(?:\.\w+)*\s+(R\d+)\s*,\s*RZ\s*,\s*RZ\s*,\s*(R\d+))"
                         r"\s*;?\s*$")


_RET_REG = re.compile(r"^\s*(?:@!?U?P[0-6]\s+)?RET\.REL(?:\.NODEC)?\s+(R\d+)"
                      r"(?:\s+(-?0x[0-9a-fA-F]+))?\s*;?\s*$")


# a predicate operand may skip the callee: only this form is followed
_PLAIN_CALL = re.compile(r"^\s*CALL\.REL(?:\.NOINC)?\s+-?0x[0-9a-fA-F]+\s*;?\s*$")


_RET_BAKE = re.compile(r"^\s*MOV(?:\.\w+)*\s+(R\d+)\s*,\s*0x([0-9a-fA-F]+)\s*;?\s*$")


_WARPSYNC_ALL = re.compile(r"^\s*WARPSYNC\.ALL\s*;?\s*$")


#: a branch each thread may take or not: a P-register guard or operand, and not BRA.U
_VECTOR_BRA = re.compile(r"^\s*(?:@!?P[0-6]\s+BRA(?!\.U)|BRA(?!\.U)(?:\.\w+)*\s+!?P[0-6]\s*,)")
#: edit_splits' budget, in rows walked per row of the program (the captured p2s call walks about 8.6)
_SPLIT_BUDGET = 20


_BREAK_ROW = re.compile(r"^\s*(?:@!?P[0-6]\s+)?BREAK(?:\.RELIABLE)?\s+B(\d+)\s*;?\s*$")


_ARMS_BARRIER = re.compile(r"^\s*BSSY(?:\.\w+)*\s+B(\d+)\s*,")


_JUMP_REG = re.compile(r"^\s*(?:@!?U?P[0-6]\s+)?BRXU?(?:\.\w+)*\s+(U?R\d+)")


_HOOK_BRA = re.compile(r"^\s*BRA\.U\s+!(UP[0-6])\s*,")


# Two of the transfers every launched lane takes together on the entry path (``uniform_transfer``): an
# unpredicated BRA (a .U one too), and a BRA.U on a uniform predicate, as its guard or as its operand. A BRA.U
# on a vector P is only the compiler's promise of uniformity, so it is neither.
_ENTRY_BRA = re.compile(r"^\s*BRA(?:\.U)?\s+(?!!?U?P[0-6T]\s*,)[^\s,;]+\s*;?\s*$")
_ENTRY_UP_BRA = re.compile(r"^\s*(?:@!?UP[0-6T]\s+BRA\.U\s+(?!!?U?P[0-6T]\s*,)|BRA\.U\s+!?UP[0-6T]\s*,\s*)"
                           r"[^\s,;]+\s*;?\s*$")
# The third: a `.ANY` vote branch, which every active lane takes or none does (rsi_core.sass_text.any_branch,
# the reported case). The repo's data shows that vote over the guard only, so the form takes a guard on any predicate and
# at most a uniform operand predicate. A vector P operand, which the vote may not cover, ends the path.
_ENTRY_ANY_BRA = re.compile(r"^\s*(?:@!?U?P[0-6T]\s+)?BRA(?:\.U)?\.ANY\s+(?:!?UP[0-6T]\s*,\s*)?"
                            r"(?!!?U?P[0-6T]\s*,)[^\s,;]+\s*;?\s*$")


_HOOK_ULOP = re.compile(r"^\s*ULOP3\.LUT\s+(UP[0-6])\s*,\s*(UR\d+)\s*,\s*(UR\d+)\s*,"
                        r"\s*(UR\d+)\s*,\s*URZ\s*,\s*0x30\s*,\s*!UPT\s*;?\s*$")


# A hook's vote: the ballot register, then the predicate it ballots, a vector P (negated or not) or PT
# (``hook_site`` checks that predicate names exactly the lanes that leave, ``vote_names``).
_HOOK_VOTE = re.compile(r"^\s*VOTEU\.ANY\s+(UR\d+)\s*,\s*UPT\s*,\s*(!?(?:PT|P[0-6]))\s*;?\s*$")
# A guard the hook proofs read lanes from: a vector P, negated (group 1 is `!`) or not. A uniform predicate is
# one register for the whole warp, which another group of it could rewrite between a vote and the row that
# reads the guard, so it is no such guard.
_P_GUARD = re.compile(r"@(!?)(P[0-6])")
# Any guard, cut off a row's text before the forms below read the rest. `exit_lanes` reads the guard it cut:
# `@PT` holds in every lane, and any other guard but a vector P's refuses, `@!PT` (no lane) among them.
_ANY_GUARD = re.compile(r"^\s*@!?U?P[0-6T]\s+")
# The rows a collective region on a site's way to its EXIT may hold (``exit_lanes``): a NOP, or a shuffle, a
# warp-wide register exchange. A warp a site sends to its exit block early skips the region, so a row with any
# effect that outlives the warp (a store, an atomic, a barrier) may not be there. ktime's gathers hold the same
# (points.collective_gather_row: NOP; the collective-copy row's copies: shuffles).
_REGION_BODY_ROOTS = ("NOP", "SHFL")
# THE P SAVE around a P site (ktime's epilogue.p_save_text and p_restore_text): a P2R of Pk alone into Rs
# ahead of the vote (group 1 Rs, group 2 the mask), and the ISETP right after the branch that sets Pk from Rs
# again (group 1 Pk, group 2 Rs).
_P_SAVE = re.compile(r"^\s*P2R\s+(R\d+)\s*,\s*PR\s*,\s*RZ\s*,\s*(0x[0-9a-f]+)\s*;?\s*$")
_P_RESTORE = re.compile(r"^\s*ISETP\.NE\.AND\s+(P[0-6])\s*,\s*PT\s*,\s*(R\d+)\s*,\s*RZ\s*,\s*PT\s*;?\s*$")
# Registers that hold a constant, which no write changes
_CONSTANT_REGS = frozenset(("PT", "UPT", "RZ", "URZ"))
# The kernel's own branches a counting site, or a copy of it in front of an edge, may send its lanes through
# to the EXIT (``exit_lanes``; ktime's C8), each read with its guard cut off: a BRA to a fixed target with no
# modifier, whose predicate operand is a vector P (group 1 its `!`, group 2 the P) or absent; and an unguarded
# BRA.U with no operand, the same jump.
_COPY_BRANCH = re.compile(r"^BRA\s+(?:(!?)(P[0-6])\s*,\s*)?(?!!?U?P[0-6T]\s*,)[^\s,;]+\s*;?\s*$")
_COPY_JUMP_U = re.compile(r"^BRA\.U\s+(?!!?U?P[0-6T]\s*,)[^\s,;]+\s*;?\s*$")
# ktime's join of a counting site's guards into one vector P (its epilogue's join_rows, C8): an unguarded PLOP3
# whose second output is PT, with three sources and the truth table of its first output.
_JOIN_PLOP3 = re.compile(r"^\s*PLOP3\.LUT\s+(P[0-6])\s*,\s*PT\s*,\s*(!?U?P[0-6T])\s*,\s*(!?U?P[0-6T])\s*,"
                         r"\s*(!?U?P[0-6T])\s*,\s*(0x[0-9a-f]+)\s*,\s*0x0\s*;?\s*$")
# A ballot of every active lane. A hook before an EXIT that takes every lane votes this way, so it names
# exactly the lanes that EXIT ends, as ktime's sites do. ktime's entry ballot in a function whose EXITs it
# counts (its ``entry_mask_rows``) has the same form: every launched lane is active on the entry path
# (``entry_rows``), so it sets the live mask URm to all of them.
_BALLOT_ALL = re.compile(r"^\s*VOTEU\.ANY\s+(UR\d+)\s*,\s*UPT\s*,\s*PT\s*;?\s*$")


# The live-mask check reads only the uniform registers a row writes (``uniform_writes``). A row the data cannot
# read writes none there only when every uniform register its text names sits inside an address operand and the
# classifier's rule writes none (the allow-list); any other unread row refuses. An
# address operand is one the data shapes M, D or T (sass-isa sass_rw_rules.operand_shape and _tok_ctx): `[...]`,
# `desc[...]`, `gdesc[...]`, `tmem[...]` and `idesc[...]`. The data backs this as far as it reaches: no entry of
# any arch writes a register inside an address operand in a form whose other operands name no uniform register
# (sass-isa tests/test_sass_sched_rowrw.py, the address-write test). For a form the data lacks, the rule and the
# text are all the check has. A constant bank `c[..][..]` is no address operand, so a uniform
# register in it refuses. A uniform name is any word spelled `UR...` or `UP...` (`UR4`, `URZ`, `UP0`, `UPT`, the
# predicate bank `UPR`), which can only over-count.
_ADDRESS_OPERAND = re.compile(r"^(?:desc|gdesc|tmem|idesc)?\[")
_UNIFORM_REG = re.compile(r"(?<![A-Za-z0-9_.])U[RP]\w*")
_ROW_HEAD = re.compile(r"^((?:@!?\S+\s+)?\S+)\s*(.*)$")


# the same hook voting on a vector P (ktime's exit kit when no UP is free): URm &= ~URb in place,
# then Pk = (URm == 0), then ``@Pk BRA``
_HOOK_PBRA = re.compile(r"^\s*@(P[0-6])\s+BRA\s")
_HOOK_ISETP = re.compile(r"^\s*ISETP\.EQ\.U32\.AND\s+(P[0-6])\s*,\s*PT\s*,\s*RZ\s*,\s*(UR\d+)\s*,"
                         r"\s*PT\s*;?\s*$")
_HOOK_ULOP_UR = re.compile(r"^\s*ULOP3\.LUT\s+(UR\d+)\s*,\s*(UR\d+)\s*,\s*(UR\d+)\s*,\s*URZ\s*,"
                           r"\s*0x30\s*,\s*!UPT\s*;?\s*$")


_WIDE_UR_LOAD = re.compile(r"^\s*(?:LDCU|ULDC)((?:\.\w+)*)\s+UR(\d+)\s*,"
                           r"\s*c\[[^\]]*\]\[[^\]]*\]\s*$")


_RET_BASE = re.compile(r"^(.*?RET\.REL(?:\.\w+)*\s+R\d+)\s+(-?0x[0-9a-fA-F]+)\s*;?\s*$")


# R2UR takes one running lane's value
_LANESET = frozenset(("VOTE", "VOTEU", "MATCH", "ELECT", "SHFL", "REDUX", "CREDUX", "R2UR"))


# the lane set or the warp's progress could depend on these
_RUN_BANNED = frozenset(("VOTE", "VOTEU", "ELECT", "MATCH", "YIELD", "NANOSLEEP"))


# roots an added region may not hold; the dual copy admits four under ``closed_region``'s proofs
_REGION_OPAQUE = frozenset((
    "RET", "BRX", "BRXU", "JMX", "JMXU", "JMP", "BMOV", "BREAK", "LEPC", "BPT",
    "RTT", "WARPSYNC", "ENDCOLLECTIVE"))


_REGION_WHY = {
    "BRX": "a jump table in the added region (per-copy tables are a later step)",
    "BRXU": "a jump table in the added region (per-copy tables are a later step)",
    "JMX": "a jump table in the added region (per-copy tables are a later step)",
    "JMXU": "a register-target jump in the added region",
    "JMP": "a register-target jump in the added region",
    "BMOV": "a barrier reload in the added region",
    "LEPC": "an LEPC in the added region (a syscall's return pc)",
    "BPT": "a trap in the added region", "RTT": "a return from a trap in the added region",
}


# not read yet (None is an answer)
_UNSET = object()


def _first(t) -> str:
    return (t or "").split(";", 1)[0].strip()


def _clone_text(t) -> str:
    return re.sub(r"\.reuse\b", "", (t or "").split(";", 1)[0]).strip()


def _table_load(t):
    m = _TABLE_LOAD.match((t or "").split(";", 1)[0])
    if m is None:
        return None
    return (m.group(1) + m.group(3)).strip(), int(m.group(2), 0) if m.group(2) else 0


@dataclasses.dataclass
class _EditedProgram:
    mine: list
    base: list
    absolute: list
    n: int
    changed: list
    kept: set
    gap: list
    jumps: dict
    opaque: bool
    why_opaque: str | None
    ext: set
    resumes: frozenset
    refuse: str | None
    label: dict
    own: dict
    copy_land: dict
    copy_why: dict
    copy_src: dict
    copy_s: int | None
    babsolute: list | None = None
    bbssy: dict | None = None
    mbssy: dict | None = None
    succ: dict | None = None
    bpairs: object = _UNSET


class _RegisterMasks:
    def __init__(self, pw, reading):
        self._pw, self._reading = pw, reading
        self.bit_of: dict = {}
        self.names: list = []
        self._writes: dict = {}
        self._reads: dict = {}
        self._kills: dict = {}
        self._all = None

    def of(self, regs) -> int:
        m = 0
        for g in regs:
            b = self.bit_of.get(g)
            if b is None:
                b = self.bit_of[g] = len(self.names)
                self.names.append(g)
            m |= 1 << b
        return m

    def writes(self, t) -> int:
        got = self._writes.get(t)
        if got is None:
            got = self._writes[t] = self.of(self._pw._row_writes(self._reading, t))
        return got

    def reads(self, t) -> int:
        got = self._reads.get(t)
        if got is None:
            got = self._reads[t] = self.of(self._pw._row_reads(self._reading, t))
        return got

    def kills(self, t) -> int:
        got = self._kills.get(t)
        if got is None:
            got = self._kills[t] = self.of(self._pw._kills(self._reading, t))
        return got

    def every(self) -> int:
        if self._all is None:
            self._all = self.of(self._pw._ALL_REGS)
        return self._all

    def named(self, mask: int) -> str:
        return ", ".join(sorted(self.names[i] for i in range(mask.bit_length()) if mask >> i & 1))


class _LandingsBase:
    def __init__(self, records, origins, words, base_words, *, sm, why,
                 copy_landings, copy_table_offset):
        self.records, self.origins = records, origins
        self.words, self.base_words = words, base_words
        self.sm, self.why = sm, why
        self.copy_landings, self.copy_table_offset = copy_landings, copy_table_offset
        self.row_of: dict = {}
        for i, o in enumerate(origins):
            if o != "new":
                self.row_of.setdefault(int(o, 0), i)
        from rsi_core import pristine_waiver as _pw
        from rsi_core import sass_text as _st
        self.pw, self.st = _pw, _st
        self.root = functools.lru_cache(maxsize=None)(_pw.opcode_root)
        self.falls = functools.lru_cache(maxsize=None)(_st.may_fall_through)
        self.guarded = functools.lru_cache(maxsize=None)(lambda t: _pw.guard_text(t) is not None)
        self.region_opaque = _pw.CALL_ROOTS | _REGION_OPAQUE
        self.memo: dict = {}
        self.rows_entry: dict = {}
        self.bakes: dict = {}
        self.reading = None
        self.bits: _RegisterMasks | None = None
        self._prog: _EditedProgram | None = None
        self._clone_prefix: dict = {}

    def writes(self, t):
        return self.pw._row_writes(self.reading, t)

    def sources(self, t):
        return self.pw._row_reads(self.reading, t)

    def program(self) -> _EditedProgram:
        if self._prog is None:
            self._prog = self._read_program()
        return self._prog

    def _read_program(self) -> _EditedProgram:
        from kerneltools.sassedit import text as _text
        mine = _text._decode_words(list(self.words))
        base = _text._decode_words(list(self.base_words))
        absolute = _text._absolute_targets(mine)
        n = len(mine)
        changed, kept, gap = self._row_changes(mine, base)
        jumps, opaque, why_opaque, ext = self._literal_edges(mine, absolute, n)
        land_rows = self._record_edges(jumps)
        recorded = {self.row_of.get(int(b_)) for b_ in (self.records or {})}
        copy_land, copy_why, copy_src, copy_s = self.derive_copy_landings(mine, absolute)
        for b, ts in copy_land.items():
            for t in ts:
                jumps.setdefault(t, []).append(b)
            land_rows[b] = tuple(ts)
            recorded.add(b)
        for k, t in enumerate(mine):
            if self.root(t) in ("BRX", "BRXU", "JMX") and k not in recorded:
                opaque = True
                why_opaque.append(copy_why.get(k) or
                                  "%s: a jump table no record names (it may land "
                                  "anywhere)" % _shape(mine, k))
                break
        refuse, pairs, label, own = self._pairing_edges(mine, absolute, land_rows, jumps)
        if self._falls_off(mine, absolute, n, jumps):
            opaque = True
            why_opaque.append("%s: the last row falls through off the rows"
                              % _shape(mine, n - 1))
        return _EditedProgram(
            mine=mine, base=base, absolute=absolute, n=n, changed=changed, kept=kept,
            gap=gap, jumps=jumps, opaque=opaque,
            why_opaque=why_opaque[0] if why_opaque else None, ext=ext,
            resumes=frozenset(k for k in (pairs or ())), refuse=refuse, label=label,
            own=own, copy_land=copy_land, copy_why=copy_why, copy_src=copy_src,
            copy_s=copy_s)

    def _row_changes(self, mine, base):
        # -> (changed per row, kept origin pcs, base rows deleted just above each row)
        changed, kept, gap, prev_pc = [], set(), [], -16
        for k, o in enumerate(self.origins):
            if o == "new":
                changed.append(True)
                gap.append(())
                continue
            pc = int(o, 0)
            kept.add(pc)
            changed.append(pc % 16 != 0 or not 0 <= pc // 16 < len(base) or base[pc // 16] != mine[k])
            gap.append(tuple(range(max(prev_pc + 16, 0) // 16, pc // 16)) if pc > prev_pc else ())
            prev_pc = max(prev_pc, pc)
        return changed, kept, gap

    def _literal_edges(self, mine, absolute, n):
        # a BSSY only arms; its BSYNC's jumps come from _pairing_edges
        root_of, pcrel = self.root, self.st.PCREL_RE
        call_roots = self.pw.CALL_ROOTS
        jumps: dict[int, list[int]] = {}
        opaque = False
        why_opaque: list = []
        ext = set()
        for k, t in enumerate(absolute):
            root = root_of(t)
            m = pcrel.match(_first(t))
            if root in call_roots:
                try:
                    tgt = int(m.group("target"), 0) if m is not None else None
                except ValueError:
                    tgt = None
                if tgt is None or tgt % 16 or not 0 <= tgt // 16 < n:
                    ext.add(k)
            if m is not None and root != "CALL":
                try:
                    tgt = int(m.group("target"), 0)
                except ValueError:
                    opaque = True
                    why_opaque.append("%s: a target that names no row" % _shape(mine, k))
                    continue
                if tgt % 16 or not 0 <= tgt // 16 < n:
                    opaque = True
                    why_opaque.append("%s: a target off the rows" % _shape(mine, k))
                    continue
                if root != "BSSY":
                    jumps.setdefault(tgt // 16, []).append(k)
            elif root in ("JMXU", "JMP"):
                opaque = True
                why_opaque.append("%s: a register-target jump" % _shape(mine, k))
        return jumps, opaque, why_opaque, ext

    def _record_edges(self, jumps) -> dict:
        # the records whose BRX and every target survive
        land_rows = {}
        for b_, ts in (self.records or {}).items():
            rb = self.row_of.get(int(b_))
            rts = [self.row_of.get(int(t_)) for t_ in ts]
            for rt in rts:
                if rb is not None and rt is not None:
                    jumps.setdefault(rt, []).append(rb)
            if rb is not None and rts and None not in rts:
                land_rows[rb] = tuple(rts)
        return land_rows

    def _pairing_edges(self, mine, absolute, land_rows, jumps):
        # a BSYNC resumes where the BSSYs arming it point, never every BSSY of its register; an
        # unpaired one refuses every landing, since the whole-function slice reads no edge
        refuse = None
        reading = _control_reading(absolute, land_rows)
        pairs, label, own = reading if reading is not None else (None, {}, {})
        if reading is None:
            refuse = "no BSYNC pairing"
        for k in sorted(set(pairs or ()) | {k for k, t in enumerate(mine) if self.root(t) == "BSYNC"}):
            got = (pairs or {}).get(k)
            if got is None or got[1] or not got[0]:
                refuse = refuse or "BSYNC at row %d pairs with no proven BSSY" % k
                continue
            for tgt in got[0]:
                jumps.setdefault(tgt, []).append(k)
        for k, lab in label.items():
            if lab is None:
                refuse = refuse or "WARPSYNC.COLLECTIVE at row %d names no row" % k
            elif k not in jumps.get(lab, ()):
                jumps.setdefault(lab, []).append(k)
        for k, wl in own.items():
            if wl is None:
                refuse = refuse or "ENDCOLLECTIVE at row %d closes no region" % k
                continue
            for w in wl:
                if k not in jumps.get(w, ()):
                    jumps.setdefault(w, []).append(k)
        return refuse, pairs, label, own

    def _falls_off(self, mine, absolute, n, jumps) -> bool:
        # a reachable last row that falls through runs into code no walk reads; padding after a
        # BRA-to-self trap is unreachable
        if not (n and (self.falls(mine[-1]) or self.root(mine[-1]) not in _END_ROOTS)):
            return False
        nxt: dict[int, set] = {}
        for tgt_, srcs_ in jumps.items():
            for s_ in srcs_:
                nxt.setdefault(s_, set()).add(tgt_)
        seen_, todo_ = set(), [0]
        while todo_:
            q = todo_.pop()
            if q in seen_ or not 0 <= q < n:
                continue
            seen_.add(q)
            todo_.extend(nxt.get(q, ()))
            m_ = self.st.PCREL_RE.match(_first(absolute[q]))
            if m_ is not None:
                try:
                    tq_ = int(m_.group("target"), 0)
                    if tq_ % 16 == 0:
                        todo_.append(tq_ // 16)
                except ValueError:
                    pass
            if self.falls(mine[q]) or self.root(mine[q]) not in _END_ROOTS:
                todo_.append(q + 1)
        return n - 1 in seen_

    def base_absolute(self) -> list:
        P = self.program()
        if P.babsolute is None:
            from kerneltools.sassedit import text as _text
            P.babsolute = _text._absolute_targets(P.base)
        return P.babsolute

    def base_bssy(self) -> dict:
        P = self.program()
        if P.bbssy is None:
            P.bbssy = self.resumes(self.base_absolute())
        return P.bbssy

    def mine_bssy(self) -> dict:
        P = self.program()
        if P.mbssy is None:
            P.mbssy = self.resumes(P.absolute)
        return P.mbssy

    def base_pairs(self):
        P = self.program()
        if P.bpairs is _UNSET:
            babsolute = self.base_absolute()
            nb = len(P.base)
            P.bpairs = _bsync_pairs(babsolute, {
                int(b_) // 16: tuple(int(t_) // 16 for t_ in ts)
                for b_, ts in (self.records or {}).items()
                if int(b_) % 16 == 0 and 0 <= int(b_) // 16 < nb})
        return P.bpairs

    def target_of(self, absolute, k):
        m = self.st.PCREL_RE.match(_first(absolute[k]))
        try:
            return int(m.group("target"), 0) // 16 if m is not None else None
        except ValueError:
            return None

    def is_control(self, t) -> bool:
        return self.root(t) in _CONTROL_ROOTS or self.st.PCREL_RE.match(_first(t)) is not None

    def succ(self, q) -> set:
        # a target off the rows is -1; a followed RET's successors are the rows after its CALLs
        P = self.program()
        if P.succ is None:
            out: dict[int, set] = {}
            for tgt, srcs in P.jumps.items():
                for s_ in srcs:
                    out.setdefault(s_, set()).add(tgt)
            P.succ = out
        t = P.mine[q]
        got = set(P.succ.get(q, ()))
        tq = self.target_of(P.absolute, q)
        if tq is not None:
            got.add(tq if 0 <= tq < P.n else -1)
        if self.root(t) not in _END_ROOTS or self.falls(t):
            got.add(q + 1 if q + 1 < P.n else -1)
        return got

    def resumes(self, absolute) -> dict:
        out: dict[str, set] = {}
        for k, t in enumerate(absolute):
            if self.root(t) == "BSSY":
                reg = re.search(r"\bB(\d+)\b", t)
                m = self.st.PCREL_RE.match(_first(t))
                try:
                    tgt = int(m.group("target"), 0) // 16 if m is not None else -1
                except ValueError:
                    tgt = -1
                out.setdefault(reg.group(0) if reg else "?", set()).add(tgt)
        return out

    def extent(self, absolute, f, bssy, own=None):
        # rows a call entering f runs before an unguarded RET, or None (nested CALL, jump table, register
        # jump, path off the rows); a BSYNC resumes where its callee alone armed it, else at every BSSY of
        # its register
        n = len(absolute)
        out, todo = set(), ([f] if f is not None else [])
        while todo:
            q = todo.pop()
            if q in out:
                continue
            if q is None or not 0 <= q < n:
                return None
            out.add(q)
            t = absolute[q]
            root = self.root(t)
            if root in self.pw.CALL_ROOTS or root in ("BRX", "BRXU", "JMX", "JMXU", "JMP"):
                return None
            mq = self.st.PCREL_RE.match(_first(t))
            if mq is not None:
                try:
                    todo.append(int(mq.group("target"), 0) // 16)
                except ValueError:
                    return None
            if root == "BSYNC":
                reg = re.search(r"\bB(\d+)\b", t)
                todo.extend(self.callee_resume(absolute, f, q)
                            or bssy.get(reg.group(0) if reg else "?", {-1}))
            if root == "ENDCOLLECTIVE":
                # None reads every collective region's, a superset
                if own is None:
                    for w, tw in enumerate(absolute):
                        if self.root(tw) == "WARPSYNC" and ".COLLECTIVE" in (tw or ""):
                            todo.append(w)
                            todo.append(self.target_of(absolute, w))
                else:
                    if own.get(q) is None:
                        return None
                    todo.extend(own[q])
            if root in ("RET", "EXIT", "KILL", "BRA") and not self.falls(t):
                continue
            todo.append(q + 1)
        return frozenset(out) if out else None

    def callee_resume(self, absolute, f, s):
        """{the row} the BSYNC at row s of the callee entered at row f resumes at, when the callee's own
        arming decides it, else None (it resumes wherever a BSSY of its register points). B-registers are
        warp state, so this proves that no thread re-arms Bn between the arm and the sync: 1. only
        a CALL to f enters the rows from f to s, and no BMOV writes a B-register; 2. every path from f
        meets one unguarded ``BSSY Bn`` and then s, with no other row naming Bn; 3. no such path leaves
        the rows or hands control away, and s is unguarded; 4. on the edited program, no row that may
        split the warp has a side in f and a side arming Bn outside it (``edit_splits``). Its joins are
        read on rows, not proven: like warp_rearm, it trusts ptxas's own rows to split no threads before a
        join's region was armed, and it checks only that the edit wrote no control row on the way into it.
        It reads no predicate, so a non-control row the edit rewrites to make a ptxas branch above the
        arming split the warp (a loop count read from the thread index) is not seen."""
        key = ("callee_resume", id(absolute), f, s)
        if key not in self.memo:
            self.memo[key] = self._callee_resume(absolute, f, s)
        return self.memo[key]

    def _callee_resume(self, absolute, f, s):
        n = len(absolute)
        reg = re.search(r"\bB\d+\b", _first(absolute[s]))
        if reg is None or self.st.may_skip(absolute[s]):
            return None
        names = re.compile(r"\b%s\b" % reg.group(0))
        stop = self.region_opaque | {"EXIT", "KILL", "BSYNC"}
        seen, todo, arms = set(), [(f, False)], set()
        while todo:  # (row, armed yet) from f until s armed
            q, armed = todo.pop()
            if (q, armed) in seen or q == s and armed:
                continue
            if q is None or not 0 <= q < n:
                return None
            seen.add((q, armed))
            t = _first(absolute[q])
            root, arm = self.root(t), _ARMS_BARRIER.match(t)
            if names.search(t):
                if arm is None or "B" + arm.group(1) != reg.group(0) or arms - {q}:
                    return None  # s unarmed, a guarded or predicated BSSY, or another row naming Bn
                arms.add(q)
                armed = True
            elif root in stop:
                return None
            if root != "BSSY" and self.st.PCREL_RE.match(t):
                todo.append((self.target_of(absolute, q), armed))
            if root not in _END_ROOTS or self.falls(t):
                todo.append((q + 1, armed))
        a = min(arms) if arms else None
        tgt = self.target_of(absolute, a) if a is not None else None
        if tgt is None or not 0 <= tgt < n:
            return None
        rows = {q for q, _ in seen} | {s}
        if 0 in rows:
            return None  # the launch enters row 0
        tables = self._table_rows(absolute)
        for y, t in enumerate(absolute):
            t = _first(t)
            root = self.root(t)
            # into a B-register, or .CLEAR of one (barrier_flow._barrier_defs's reading)
            if root == "BMOV" and (".CLEAR" in t or re.match(r"^(?:@\S+\s+)?BMOV(?:\.\w+)*\s+B\d+\s*,", t)):
                return None
            lands = list(tables.get(y, [None])) if root in ("BRX", "BRXU", "JMX", "JMXU", "JMP") else []
            if self.st.PCREL_RE.match(t):
                lands.append(self.target_of(absolute, y))
            if None in lands:
                return None  # it may land anywhere
            for x in lands:
                if x in rows and (root == "BSSY" or y not in rows) and \
                        not (x == f and root in self.pw.CALL_ROOTS):
                    return None
            if y + 1 in rows and y not in rows and (root not in _END_ROOTS or self.falls(t)):
                return None
        if absolute is self.program().absolute and self.edit_splits(f, names, rows):
            return None
        return frozenset((tgt,))

    def edit_splits(self, f, names, rows) -> bool:
        # True when a row of the edited program may send a warp's threads two ways (a vector-guarded BRA,
        # a guarded RET or BSYNC, a jump table with two landings), one side reaching f and another arming
        # its register outside ``rows`` (a row naming it, or a CALL into a callee whose rows do) before a
        # join, so those threads may re-arm it while the others wait in f. A join is an unguarded
        # WARPSYNC.ALL or a BSYNC that holds (``hold``). It reads no predicate, so a uniform split counts;
        # it takes a WARPSYNC.ALL on each side as a join, though they may be two rows; once its walks have
        # spent a budget of rows they stop and it answers True.
        P = self.program()
        text = [_first(t) for t in P.mine]
        reg = [(re.findall(r"\bB\d+\b", t) or [None])[0] for t in text]
        calls = {c: self.target_of(P.absolute, c) for c, t in enumerate(text)
                 if self.root(t) in self.pw.CALL_ROOTS}
        into = {f} | {c for c, g in calls.items() if g == f}
        bssy = [a for a, t in enumerate(text) if self.root(t) == "BSSY"]
        ws = [_WARPSYNC_ALL.match(t) is not None for t in text]
        spent, holds, cleans, limit = [0], {}, {}, _SPLIT_BUDGET * P.n

        # same_control is _ControlProof's, which _LandingsCall mixes in beside this class
        def kept(y, o, t):  # no control row added, rewritten (same_control: the base's) or deleted just above it
            q = int(o, 0) // 16 if o != "new" and int(o, 0) % 16 == 0 else -1
            ok = 0 <= q < len(P.base)
            return not any(self.is_control(P.base[g]) for g in P.gap[y]) and \
                (not (self.is_control(t) or ok and self.is_control(P.base[q])) or
                 ok and not (P.changed[y] and not self.same_control(y, q)))

        edited = [not kept(y, o, t) for y, (o, t) in enumerate(zip(self.origins, P.mine))]
        cum = list(itertools.accumulate(edited, initial=0))

        def edges(q):
            # the rows after q: a CALL and a BSSY fall through, and a RET returns below every CALL
            if self.root(text[q]) == "RET":
                return [c + 1 for c in calls] + [q + 1] * self.falls(text[q])
            return [q + 1] if self.root(text[q]) in self.pw.CALL_ROOTS | {"BSSY"} else self.succ(q)

        def walk(todo, step):
            seen = set()
            while todo and spent[0] < limit:
                x = todo.pop()
                if x not in seen and 0 <= x[0] < P.n:
                    seen.add(x)
                    spent[0] += 1
                    todo.extend(step(*x))
            return {q for q, _ in seen}

        def hold(k, b):
            # warp_rearm's holdable read on rows: the BSYNC at k and every BSSY arming it are unguarded,
            # and no BREAK or re-arm of its register follows those BSSYs before a BSYNC of it, in a callee
            # CALLed there too (holdable enters a callee only when it arms a barrier itself); and, unlike
            # holdable, the edit wrote no control row (``kept``) among those rows, the rows from the arming
            # to the seed b, or the rows a walk back from b meets before an arming and then before a
            # WARPSYNC.ALL (an added one joins, as on a side), since threads that split before the arming
            # or enter its region past it are not in its mask
            if k not in holds:
                arms = [a for a in bssy if reg[a] == reg[k] and self.target_of(P.absolute, a) in self.succ(k)]
                after = walk([(a + 1, 0) for a in arms], lambda y, c: [] if own(y, k, ("BSYNC", "BSSY")) else
                             body(y, c) + [(calls.get(y), 1)] * (calls.get(y) is not None))
                holds[k] = arms if arms and not any(self.st.may_skip(P.mine[y]) for y in arms + [k]) \
                    and not any(own(y, k, ("BREAK", "BSSY")) for y in after) else []
            if (k, b) not in cleans:
                lo, hi = min(holds[k] + [b]), max(holds[k] + [b])
                cleans[k, b] = bool(holds[k]) and not edited[k] and cum[hi + 1] == cum[lo] and not any(
                    edited[q] and not ws[q] for q in walk([(b, 0)], lambda q, past: [] if past and ws[q] else
                                                          [(p, past or q in holds[k]) for p in back.get(q, ())]))
            return cleans[k, b]

        def own(y, k, roots):
            return reg[y] == reg[k] and self.root(text[y]) in roots

        def nxt(q, armed, b):
            # a side of the seed b: its rows after q and the regions it armed; a BSYNC of one it armed passes
            if ws[q] or self.root(text[q]) == "BSYNC" and reg[q] not in armed and hold(q, b):
                return []
            armed = armed | {reg[q]} if self.root(text[q]) == "BSSY" else armed
            return [(x, armed) for x in edges(q)]

        def body(q, c):  # a callee's rows, to its RETs (c: inside a callee)
            return [] if c and self.root(text[q]) == "RET" and not self.falls(text[q]) else \
                [(x, c) for x in edges(q)]

        other = {g for g in set(calls.values()) - {f, None}
                 if any(names.search(text[q]) for q in walk([(g, 1)], body))}
        arming = {q for q, t in enumerate(text) if q not in rows and names.search(t)} | \
            {c for c, g in calls.items() if g in other}
        back: dict = {}
        for q in range(P.n):
            for x in edges(q):
                back.setdefault(x, []).append(q)
        reach = walk([(q, 0) for q in into], lambda q, _: [(p, 0) for p in back.get(q, ()) if not ws[p]])
        for b, t in enumerate(text):
            if self.root(t) == "RET" and self.falls(t):
                ends = [[c + 1 for c in calls], [b + 1]]
            elif _VECTOR_BRA.match(t) or self.root(t) in ("BRX", "BRXU", "JMX") or \
                    self.root(t) == "BSYNC" and self.st.may_skip(t):
                ends = [[x] for x in self.succ(b)]
            else:
                continue
            if reach.isdisjoint(x for e in ends for x in e):
                continue
            sides = [walk([(x, frozenset()) for x in e], lambda q, a, b=b: nxt(q, a, b)) for e in ends]
            if any(i != j and sides[i] & into and sides[j] & arming
                   for i in range(len(sides)) for j in range(len(sides))):
                return True
        return spent[0] >= limit

    def _table_rows(self, absolute) -> dict:
        # {jump-table row: its landing rows (None: a row gone)} of the edited program, or of the base one
        P = self.program()
        if absolute is P.absolute:
            row, out = self.row_of.get, {b: list(ts) for b, ts in P.copy_land.items()}
        else:
            row, out = (lambda pc: pc // 16 if pc % 16 == 0 else None), {}
        for b, ts in (self.records or {}).items():
            out.setdefault(row(int(b)), []).extend(row(int(t)) for t in ts)
        return out


def _control_reading(texts: list[str], landings: dict):
    pairs = _bsync_pairs(texts, landings)
    if pairs is None:
        return None
    try:
        from sass_sched.cfg import collective_regions, dead_transfer, metas_for
        ctx = [(t or "").split(";", 1)[0].strip() for t in texts]
        roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas_for(ctx), ctx)]
        a2i = {16 * i: i for i in range(len(ctx))}
        label, own = collective_regions(roots, ctx, a2i.get)
    except Exception:  # noqa: BLE001 - unread
        return None
    return pairs, label, own


def _bsync_pairs(texts: list[str], landings: dict):
    """``{BSYNC row: (resume rows, unresolved)}`` from sass_sched.cfg.bsync_resume, or None (every BSYNC
    unresolved)."""
    from kerneltools.sassedit import sched as _sched
    if not _sched.stall_on_path():
        return None
    try:
        from sass_sched.cfg import bsync_resume as _resume, metas_for
        if "landings" not in inspect.signature(_resume).parameters:
            return None
        ctx = [(t or "").split(";", 1)[0].strip() for t in texts]
        return _resume(ctx, [16 * i for i in range(len(ctx))], metas_for(ctx),
                       landings={int(b): tuple(int(t) for t in ts)
                                 for b, ts in landings.items()})
    except Exception:  # noqa: BLE001 - unpaired
        return None

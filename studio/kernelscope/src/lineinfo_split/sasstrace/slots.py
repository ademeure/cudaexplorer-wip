"""The slot plan: what the copy of each row records (docs/SASS_TRACE.md §1-§3b).

Write sets come from ``sass_rw.classify`` through regflow_edge (the scheduler's per-arch R/W tiers), pairs
expanded. A P is recorded as a ``VOTE.ANY`` ballot, not P2R: sass_rw under-claims P2R's mask-selected
reads, so a SCHED P2R could issue before a scoreboarded predicate landed. Unknown and asynchronous rows get
a note slot; an async row paired with its wait also records ``AR`` slots there. Read sets come from the same
classifier: a row's read slots (``read_slots``) are recorded before it runs, and a memory row whose address
operand has one of the exact forms (``address_form``) lets the host compute each lane's address.
"""
from __future__ import annotations

import contextlib
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..inline_sass import regflow_edge as _rfe
from ..sasstext import base_opcode as root_of
from .model import (KIND_AR, KIND_IN_P, KIND_IN_R, KIND_IN_UR, KIND_MAP, KIND_NOTE, KIND_P, KIND_R, KIND_UP,
                    KIND_UR, PROFILE_VECTOR, READS_ADDRESS, READS_ALL, READS_MEMORY, READS_NONE, Guard,
                    SasstraceError, Slot)

__all__ = ["rw_classifier", "guard_of", "slot_plan", "refuse_rows",
           "UNSUPPORTED_ROOTS", "CARRIED_CALL_RE", "ret_rel_base",
           "ASYNC_DEST_ROOTS", "async_pairs", "AsyncPair", "named_units",
           "warpgroup_rows", "warpgroup_selection", "WARPGROUP_SIZE", "syscall_sites",
           "SYSCALL_ARG_R", "SYSCALL_RETURN_PAIR", "SYSCALL_KEPT_UR",
           "SYSCALL_KEPT_R_FROM", "NDEBUG_FIX", "JumpTable", "jump_table_dispatch",
           "JUMP_TABLE_ROOTS", "MEMORY_ROOTS", "read_slots", "address_regs", "address_form", "access_bytes",
           "TMA_OPS",
           "tma_form", "tma_tile", "map_slots", "TMA_COORD0"]

# roots the copy cannot carry, except the call idioms, system calls and proven jump tables it does carry
UNSUPPORTED_ROOTS = frozenset({
    "CALL", "CALLA", "CALLU", "RET", "RETU", "LONGJMP",
    "BRX", "BRXU", "JMX", "JMXU", "JMP",
    "LEPC", "RPCMOV", "USETMAXREG",
})
# roots that can hand the return-PC register a pc or read it as one: with none, an RPCMOV is a spill
_RPC_AS_PC = frozenset({"CALL", "CALLA", "CALLU", "RET", "RETU", "LONGJMP", "LEPC"})
#: the two halves of ptxas's spill through the return-PC register (_rpc_spill_rows)
_RPC_PARK_RE = re.compile(r"^RPCMOV\.32\s+Rpc\.LO\s*,\s*R\d+\s*;?$")
_RPC_TAKE_RE = re.compile(r"^RPCMOV\.32\s+R\d+\s*,\s*Rpc\.LO\s*;?$")
# indirect branches the copy redispatches: target = pc + 16 + imm + entry (cudaparsers jumptable.rs). A JMX
# is not one: its register holds an absolute address, and cuda-edit cannot rewrite its table.
JUMP_TABLE_ROOTS = frozenset({"BRX", "BRXU"})
_INDIRECT_ROOTS = frozenset({"BRX", "BRXU", "JMX", "JMXU", "JMP"})
# the carried local-subroutine idiom: CALL.REL.NOINC <pc> (ktime plan.call_bakes) and
# RET.REL[.NODEC] Rn <base>
CARRIED_CALL_RE = re.compile(
    r"^(?:@!?U?P[T0-7]\s+)?CALL\.REL\.NOINC\s+0x[0-9a-fA-F]+\s*;?\s*$")
_RET_REL_RE = re.compile(
    r"^(?:@!?U?P[T0-7]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+\s+"
    r"(?:(?P<hex>-?0x[0-9a-fA-F]+)|`\((?P<label>[^)\s]+)\))\s*;?\s*$")


# a system call: unguarded, absolute, through a register pair (the address from constant bank 4)
_SYSCALL_CALL_RE = re.compile(r"^CALL\.ABS\.NOINC\s+R(\d+)\s*;?\s*$")


def _opcode(text: str) -> str:
    parts = text.strip().split()
    if not parts:
        return ""
    return parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]

#: the row that forms a return address (hex-resolved texts)
_LEPC_RE = re.compile(r"^LEPC\s+R(\d+),\s*(0x[0-9a-fA-F]+)\s*;?\s*$")

# The system-call ABI as nvcc 13.4's ptxas keeps it on sm_100a/103a (read off its allocation around vprintf
# and __assertfail): arguments R4..R15, return address R20:R21, R1 the stack pointer. Values live across a
# call sit only in R1, R2, R16..R19, R22+ and UR36..UR63, never in a predicate, so the kit takes only R22+
# and UR36..UR63.
SYSCALL_ARG_R = tuple(range(4, 16))
SYSCALL_RETURN_PAIR = (20, 21)
SYSCALL_KEPT_UR = (36, 63)
SYSCALL_KEPT_R_FROM = 22

# How a build drops an assert's call. The serve refuses -D (serve/nvcc_policy.py), so the source form comes
# first; the #include matters because only a later <cassert> reads NDEBUG again (nvcc 13.4).
NDEBUG_FIX = ("an assert: '#define NDEBUG' then '#include <cassert>' at the "
              "top of the source, or -DNDEBUG where the nvcc flag policy allows it")


def syscall_sites(function: str, texts: Sequence[str], addrs: Sequence[int],
                  block_of: Sequence[int], writes: Callable[[int], Iterable[str]],
                  listed: Iterable[int]) -> Dict[int, int]:
    """``{CALL row: LEPC row}`` for every system call, or a ``sasstrace_call`` refusal naming why a
    ``CALL.ABS`` is not one. A system call is an unguarded ``CALL.ABS.NOINC Rn`` on EIATTR_SYSCALL_OFFSETS
    with an ``LEPC R20`` naming the row after it earlier in its block and nothing between writing R20:R21
    (a block is entered only at its first row, so the routine returns to the row after the CALL)."""
    listed = {int(o) for o in listed}
    out: Dict[int, int] = {}
    paired: Dict[int, int] = {}

    def refuse(i: int, why: str) -> None:
        raise SasstraceError(
            "sasstrace_call",
            f"function {function!r}: the CALL at row {i} (0x{addrs[i]:x}, {texts[i].strip()!r}) {why}. "
            "SASS trace follows a call to a system routine (vprintf from a printf, __assertfail from an "
            "assert) only in ptxas's form, where the copy can name its own return row; any other absolute "
            f"call would return into the original rows. Fix: trace a build without it ({NDEBUG_FIX})",
            detail={"function": function, "row": i, "text": texts[i],
                    "why": why})

    for i, t in enumerate(texts):
        if root_of(t) != "CALL" or ".ABS" not in _opcode(t):
            continue
        m = _SYSCALL_CALL_RE.match(t.strip())
        if m is None:
            refuse(i, "is not the unguarded CALL.ABS.NOINC Rn a system call is")
        if int(addrs[i]) not in listed:
            refuse(i, "is not on the function's EIATTR_SYSCALL_OFFSETS list, so "
                      "ptxas made no call to a system routine here: its "
                      "callee, and where it returns, are unknown")
        if i + 1 >= len(texts):
            refuse(i, "is the last row: it has no return row")
        ret = int(addrs[i + 1])
        j = i - 1
        while j >= 0 and block_of[j] == block_of[i] and root_of(texts[j]) != "LEPC":
            j -= 1
        if j < 0 or block_of[j] != block_of[i]:
            refuse(i, "has no LEPC in its block to form its return address")
        lm = _LEPC_RE.match(texts[j].strip())
        if lm is None or int(lm.group(1)) != SYSCALL_RETURN_PAIR[0]:
            refuse(i, f"takes its return address from row {j} "
                      f"({texts[j].strip()!r}), not from an unguarded "
                      f"LEPC R20 (the pair a system routine returns through)")
        if int(lm.group(2), 16) != ret:
            refuse(i, f"has its LEPC (row {j}) name 0x{int(lm.group(2), 16):x}, "
                      f"not the row after the CALL (0x{ret:x})")
        for k in range(j + 1, i):
            hit = {f"R{r}" for r in SYSCALL_RETURN_PAIR} & set(writes(k))
            if hit:
                refuse(i, f"has row {k} ({texts[k].strip()!r}) write "
                          f"{sorted(hit)} between its LEPC (row {j}) and the call")
        if j in paired:
            refuse(i, f"shares its LEPC (row {j}) with the CALL at row {paired[j]}")
        paired[j] = i
        out[i] = j
    return out


def ret_rel_base(text: str, function: str) -> Optional[int]:
    """The base a ``RET.REL Rn <base>`` adds its register to: the absolute operand, or 0 for the function's
    own symbol (baked return pcs are function-relative); None otherwise."""
    m = _RET_REL_RE.match(text.strip())
    if m is None:
        return None
    if m.group("hex") is not None:
        return int(m.group("hex"), 16)
    return 0 if m.group("label") == function else None


# Roots whose register destination is written asynchronously, readable only after a wait (async_pairs).
# The UTC family writes tensor memory, not registers.
ASYNC_DEST_ROOTS = frozenset({"HGMMA", "IGMMA", "QGMMA", "BGMMA",
                              "LDTM", "LDTMU"})
_ASYNC_PREFIXES = ("UTC",)
# warpgroup MMAs (wgmma.mma_async): accumulators complete at WARPGROUP.DEPBAR.LE gsb0, 0x0
_GMMA_ROOTS = frozenset({"HGMMA", "IGMMA", "QGMMA", "BGMMA"})
# tcgen05.ld: wait::ld emits no row; the load arms a write scoreboard and the first wait on it is the wait
_TMEM_LOAD_ROOTS = frozenset({"LDTM"})
# LDTMU is in no arch's schema and has no scheduler latency class, so it never pairs
_UNPAIRED_ASYNC = {"LDTMU": ("LDTMU is in no arch's schema and the scheduler of "
                             "record has no latency class for it, so neither its "
                             "wait nor the copy's can be read")}
# a DEPBAR's extra-scoreboard list ({4,3}), a form the rule does not read
_DEPBAR_SET_RE = re.compile(r"\{([0-9,\s]*)\}")
_WG_WAIT_RE = re.compile(r"^WARPGROUP\.DEPBAR\.LE\s+gsb0\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")
# DEPBAR.LE SBn, k (the counter semantics regflow_edge.uniform_writes_pending reads)
_DEPBAR_RE = re.compile(r"^DEPBAR(?:\.LE)?\s+SB(\d)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")
_GSB0_RE = re.compile(r",\s*gsb0\s*;?\s*$")
# rows that can move a lane off the straight line between an async row and its wait
_LEAVE_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL",
                          "CALLA", "CALLU", "RET", "RETU", "EXIT", "KILL", "BPT",
                          "TRAP", "BREAK", "LONGJMP", "RTT"})
#: an unguarded jump whose only operand is its target: every lane takes it
_JUMP_ALL_RE = re.compile(r"^(?:BRA|JMP)(?:\.U)?\s+(?:0x[0-9a-fA-F]+|`?\([\w.$]+\))\s*;?$")
#: ``Slot.at`` placements (model.Slot)
AT_AFTER, AT_BEFORE = "after", "before"


WARPGROUP_SIZE = 4  # wgmma and setmaxnreg are .sync.aligned over warps 4k..4k+3 of a CTA


def warpgroup_rows(texts: Sequence[str]) -> List[int]:
    """Rows that the warps of a group must run in the same copy."""
    collective = _GMMA_ROOTS | {"WARPGROUP", "USETMAXREG"}
    return [i for i, t in enumerate(texts) if root_of(t) in collective]


def _spell_warps(first: int, count: int) -> str:
    return f'warps {{"first": {first}, "count": {count}}}'


def warpgroup_set_check(texts: Sequence[str], block, warp_ids: Sequence[int]) -> None:
    """A set of traced warps (global indices) of a kernel with warpgroup-collective rows takes whole
    warpgroups, as a range does (:func:`warpgroup_selection`); one that splits a group refuses
    ``sasstrace_selection``, naming the ``in_block`` range that holds it."""
    if not warpgroup_rows(texts):
        return
    b = (list(block) + [1, 1, 1])[:3]
    wpb = max(1, (b[0] * b[1] * b[2] + 31) // 32)
    chosen = set(warp_ids)
    for w in warp_ids:
        cta, in_cta = divmod(w, wpb)
        lo = (in_cta // WARPGROUP_SIZE) * WARPGROUP_SIZE
        group = range(cta * wpb + lo, cta * wpb + min(lo + WARPGROUP_SIZE, wpb))
        if not chosen.issuperset(group):
            raise SasstraceError(
                "sasstrace_selection",
                f"warp {w} is traced without the rest of its warpgroup (warps {group[0]}.."
                f"{group[-1]}): the kernel runs warpgroup-collective rows, so a set takes whole "
                f"warpgroups: in_block {lo}-{lo + len(group) - 1} for this one")


def warpgroup_selection(texts: Sequence[str], block, first: int, count: int, *,
                        given: bool = True,
                        spell: Callable[[int, int], str] = _spell_warps
                        ) -> Tuple[int, int, Optional[str]]:
    """The traced warp range of a kernel with warpgroup-collective rows -> ``(first, count, note)``.

    Only traced warps run the copy, and a warpgroup split between two copies breaks
    ``.sync.aligned``, so traced warps form whole groups ``4k..min(4k+3, warps per block - 1)``. Not
    ``given``: the whole warpgroups of CTA 0 that cover the default's ``count`` warps (the first group when
    the default is one warp). A splitting range refuses ``sasstrace_selection``."""
    rows = warpgroup_rows(texts)
    if not rows:
        return first, count, None
    b = (list(block) + [1, 1, 1])[:3]
    wpb = max(1, (b[0] * b[1] * b[2] + 31) // 32)
    if not given:
        n = min(-(-max(int(count), 1) // WARPGROUP_SIZE) * WARPGROUP_SIZE, wpb)
        return 0, n, (f"the kernel runs warpgroup-collective rows (row {rows[0]}: "
                      f"{texts[rows[0]].strip()}), so the trace takes whole "
                      f"warpgroups by default: warps 0..{n - 1}")
    last = first + count - 1
    c0, w0 = divmod(first, wpb)
    c1, w1 = divmod(last, wpb)
    lo = c0 * wpb + (w0 // WARPGROUP_SIZE) * WARPGROUP_SIZE
    hi = c1 * wpb + min((w1 // WARPGROUP_SIZE) * WARPGROUP_SIZE + WARPGROUP_SIZE - 1, wpb - 1)
    if (lo, hi) != (first, last):
        raise SasstraceError(
            "sasstrace_selection",
            f"warps {first}..{last} split a warpgroup: the kernel runs warpgroup-collective "
            f"rows (row {rows[0]}: {texts[rows[0]].strip()}), and only the traced warps run "
            "the instrumented copy, so a warpgroup would run its collective half in the copy and "
            "half in the original (undefined for .sync.aligned). Trace whole warpgroups (4 "
            f"warps 4k..4k+3 of a block of {wpb} warp(s)): {spell(lo, hi - lo + 1)}",
            detail={"first": first, "count": count, "aligned": {"first": lo,
                    "count": hi - lo + 1}, "warps_per_block": wpb, "row": rows[0]})
    return first, count, None


class AsyncPair:
    """An async row paired with its wait: values are recorded ``at`` (after or before) the ``wait`` row's
    copy. ``chain``: later warpgroup MMAs before the wait with the registers each may write; the value at
    the wait is the last writer's."""
    __slots__ = ("row", "wait", "at", "how", "regs", "chain")

    def __init__(self, row: int, wait: int, at: str, how: str, regs: Sequence[int],
                 chain: Sequence[Tuple[int, Sequence[int]]] = ()):
        self.row, self.wait, self.at, self.how = row, wait, at, how
        self.regs = tuple(regs)
        self.chain = tuple((int(j), tuple(rs)) for j, rs in chain)

    def __repr__(self) -> str:
        return f"AsyncPair(row={self.row}, wait={self.wait}, at={self.at!r})"


def _count(text: str) -> int:
    return int(text, 16) if text.lower().startswith("0x") else int(text)


def _r_units(names: Iterable[str]) -> Tuple[List[int], List[str]]:
    """``(R indices, every other unit)`` of a write or read set."""
    rs, other = set(), set()
    for n in names:
        m = _R_RE.match(n)
        if m:
            rs.add(int(m.group(1)))
        else:
            other.add(n)
    return sorted(rs), sorted(other)


def async_pairs(texts: Sequence[str], classify: Callable, ctrl: Sequence,
                block_of: Sequence[int], cfg: Any = None,
                jump_tables: Iterable[int] = ()
                ) -> Tuple[Dict[int, AsyncPair], Dict[int, str]]:
    """The placement rule (docs/SASS_TRACE.md §3a): each async row paired with the wait after which its
    destinations hold their value -> ``({row: AsyncPair}, {row: why not})``.

    The wait must sit on the straight line after the row in its own block (entered only at its first row,
    so every path to the wait ran the row, and no ``_LEAVE_ROOTS`` row lies between). A warpgroup MMA pairs
    with an unguarded ``WARPGROUP.DEPBAR.LE gsb0, 0x0`` after a committing gsb0 row, recorded after it; a
    tensor-memory load with the first row whose control word waits its write scoreboard, recorded before
    it (or after an unguarded ``DEPBAR.LE SBn, 0x0``). A guarded row, a non-vector destination, an
    unmodelled write set or a row touching the destinations in between refuses."""
    n = len(texts)
    jt = frozenset(int(r) for r in jump_tables)
    pairs: Dict[int, AsyncPair] = {}
    refused: Dict[int, str] = {}
    rw_of: Dict[int, Any] = {}

    def rw(k: int):
        if k not in rw_of:
            rw_of[k] = classify_row(classify, texts[k], k)
        return rw_of[k]

    for i, text in enumerate(texts):
        root = root_of(text)
        gmma, tmem = root in _GMMA_ROOTS, root in _TMEM_LOAD_ROOTS
        if guard_of(text).kind == "never":
            continue
        if root in _UNPAIRED_ASYNC:
            refused[i] = _UNPAIRED_ASYNC[root]
            continue
        if not (gmma or tmem):
            continue
        why = _pair_one(i, texts, rw, ctrl, block_of, gmma, n)
        if not isinstance(why, str) and gmma:
            fence = _fenced_after_wait(why, texts, rw, block_of, cfg, jt)
            if fence is not None:
                why = fence
        if isinstance(why, str):
            refused[i] = why
        else:
            pairs[i] = why
    return pairs, refused


def _fenced_after_wait(p: "AsyncPair", texts: Sequence[str], rw: Callable,
                       block_of: Sequence[int], cfg: Any,
                       jump_tables: frozenset = frozenset()) -> Optional[str]:
    """None when every path from the wait meets a ``WARPGROUP.ARRIVE`` (wgmma.fence) or an unguarded EXIT
    before a warpgroup MMA touching a captured register, else why not: PTX orders our read before a later
    wgmma only through the fence. Walks the CFG of record; a proven jump table's BRX ends its block."""
    mine = {f"R{r}" for r in p.regs}
    blocks = getattr(cfg, "blocks", None)
    succ: Dict[int, List[int]] = {u: [v for v, _k in vs]
                                  for u, vs in (getattr(cfg, "succ", None) or {}).items()}
    seen: Set[int] = set()
    todo: List[Tuple[int, int]] = [(block_of[p.wait], p.wait + 1)]
    while todo:
        b, j = todo.pop()
        n = len(texts)
        while j < n and block_of[j] == b:
            t = texts[j]
            root = root_of(t)
            g = guard_of(t).kind
            if root == "WARPGROUP" and _opcode(t).startswith("WARPGROUP.ARRIVE") and g == "none":
                break
            if root == "EXIT" and g == "none":
                break
            if root in ("CALL", "CALLA", "CALLU", "RET", "RETU", "BRX", "BRXU",
                        "JMX", "JMXU", "JMP") and not (
                            j in jump_tables and root in JUMP_TABLE_ROOTS
                            and blocks is not None):
                return (f"row {j} ({t.strip()!r}) after its wait leaves the CFG the "
                        f"rule walks before a WARPGROUP.ARRIVE")
            if root in _GMMA_ROOTS and g != "never":
                k = rw(j)
                if k.unknown or mine & (set(k.writes) | set(k.reads)):
                    return (f"row {j} ({t.strip()!r}) reaches the captured registers "
                            f"after the wait at row {p.wait} with no WARPGROUP.ARRIVE "
                            f"(wgmma.fence) between, so a read there would race it")
            j += 1
        else:
            if blocks is None:
                return (f"the rows after the block of its wait (row {p.wait}) are "
                        f"not known (no CFG), so no WARPGROUP.ARRIVE can be shown "
                        f"before the next warpgroup MMA")
            for v in succ.get(b, ()):
                if v not in seen:
                    seen.add(v)
                    todo.append((v, blocks[v][0]))
    return None


def _pair_one(i: int, texts: Sequence[str], rw: Callable, ctrl: Sequence,
              block_of: Sequence[int], gmma: bool, n: int):
    """One async row's :class:`AsyncPair`, or the reason it has none."""
    text = texts[i]
    if guard_of(text).kind != "none":
        return ("it is guarded, so which lanes it wrote is not known at the "
                "wait")
    me = rw(i)
    if me.unknown:
        return "sass_rw does not model its write set"
    regs, other = _r_units(me.writes)
    if other or not regs:
        return (f"it writes {sorted(other) or 'no register'}, and only vector "
                f"registers are captured at a wait")
    mine = {f"R{r}" for r in regs}
    wb = None
    if not gmma:
        if ctrl[i] is None:
            return "its control word is unknown, so the scoreboard it arms is too"
        wb = int(ctrl[i][2])
        if not 0 <= wb < 6:
            return ("it arms no write scoreboard, so no wait on it can be "
                    "found in the control words")
    blk = block_of[i]
    chain: List[Tuple[int, List[int]]] = []
    j = i + 1
    while j < n and block_of[j] == blk:
        t = texts[j]
        body = t.strip()
        root = root_of(t)
        g = guard_of(t).kind
        if gmma and root == "WARPGROUP" and ".DEPBAR" in _opcode(t):
            if g != "none":
                return f"its wait at row {j} ({body!r}) is guarded"
            m = _WG_WAIT_RE.match(body)
            if m is None:
                return f"its wait at row {j} ({body!r}) is a form the rule does not know"
            if _count(m.group(1)) != 0:
                return (f"the wait at row {j} ({body!r}) leaves "
                        f"{_count(m.group(1))} group(s) pending, so it may not "
                        f"cover this row (its wait may be in a later iteration)")
            # the commit must run: a gsb0 on a guarded MMA commits nothing for certain
            if not any(root_of(texts[k]) in _GMMA_ROOTS and _GSB0_RE.search(texts[k].strip())
                       and guard_of(texts[k]).kind == "none" for k in range(i, j)):
                return (f"no gsb0 row at or after it commits its group before "
                        f"the wait at row {j}")
            return AsyncPair(i, j, AT_AFTER, f"the warpgroup wait at row {j} "
                             f"({body})", regs, chain)
        if not gmma:
            c = ctrl[j]
            if c is None:
                return (f"row {j} ({body!r}) lies before its wait and its control "
                        f"word is unknown (it may carry the wait)")
            if (int(c[4]) >> wb) & 1:
                # the control word's wait holds this row's issue
                return AsyncPair(i, j, AT_BEFORE, f"the wait on SB{wb} that row "
                                 f"{j} ({body}) carries", regs)
            if root == "DEPBAR":
                dm = _DEPBAR_RE.match(body) if g == "none" else None
                named = f"SB{wb}" in body or any(
                    str(wb) in [x.strip() for x in m.group(1).split(",")]
                    for m in _DEPBAR_SET_RE.finditer(body))
                if dm is None and named:
                    return (f"row {j} ({body!r}) is a scoreboard wait the rule "
                            f"cannot read as covering SB{wb}")
                if dm is not None and int(dm.group(1)) == wb:
                    if _count(dm.group(2)) != 0:
                        return (f"row {j} ({body!r}) waits SB{wb} down to "
                                f"{_count(dm.group(2))} pending, so it may not cover this row")
                    # the drain row is itself the wait: record after it
                    return AsyncPair(i, j, AT_AFTER, f"the scoreboard drain at "
                                     f"row {j} ({body})", regs)
        if root in _LEAVE_ROOTS:
            if g == "none" and _JUMP_ALL_RE.match(body):
                # every lane jumps: none is lost, the wait is elsewhere
                return (f"its wait lies past row {j} ({body!r}), a jump every "
                        f"lane takes: the wait is past a join that other paths can "
                        "reach, and a load pairs only with a wait in its own block")
            return (f"row {j} ({body!r}) can take lanes away before its wait")
        k_rw = rw(j)
        if k_rw.unknown:
            return (f"row {j} ({body!r}) lies before its wait and sass_rw does "
                    f"not model what it writes")
        if gmma and root in _GMMA_ROOTS:
            # a later chain MMA accumulates into them in order, so the value at the wait is its; a guarded
            # one writes some lanes only
            hit, _o = _r_units(set(k_rw.writes) & mine)
            if hit and g not in ("none", "never"):
                return (f"row {j} ({body!r}), a guarded warpgroup MMA, may write "
                        f"{['R%d' % r for r in hit[:4]]} on some lanes before its wait")
            if g != "never":
                chain.append((j, _r_units(k_rw.writes)[0]))
        else:
            # any other row touching them refuses
            for verb, units in (("writes", k_rw.writes), ("reads", k_rw.reads)):
                hit = sorted(mine & set(units), key=lambda u: int(u[1:]))
                if hit:
                    return (f"row {j} ({body!r}) {verb} {hit[:4]} before its "
                            f"wait (the register is reused before the value is complete)")
        j += 1
    what = ("WARPGROUP.DEPBAR" if gmma else f"wait on its scoreboard SB{wb}")
    return (f"its block ends at row {j - 1} with no {what} after it: the wait is "
            f"past a branch or in another loop iteration")

_GUARD_RE = re.compile(r"^\s*@(?P<neg>!?)(?P<kind>U?P)(?P<idx>\d+|T)\s+")
_R_RE = re.compile(r"^R(\d+)$")
_UR_RE = re.compile(r"^UR(\d+)$")
_P_RE = re.compile(r"^P(\d+)$")
_UP_RE = re.compile(r"^UP(\d+)$")


@contextlib.contextmanager
def rw_classifier(arch: str):
    """``(classify, parse_inst, report)`` with the arch's R/W tiers live, under the tier lock for the whole
    body: sass_rw holds one tier in module globals (the ktime.liveness.FunctionLiveness rule)."""
    m = _rfe.stall_mods()
    sass_rw = m["sass_rw"]
    with _rfe.TIER_LOCK:
        report = _rfe.load_rw_tiers(arch)
        yield sass_rw.classify, sass_rw.parse_inst, report


def guard_of(text: str) -> Guard:
    """The row's guard as the record's vote must read it."""
    m = _GUARD_RE.match(text)
    if m is None:
        return Guard("none")
    neg = bool(m.group("neg"))
    if m.group("idx") == "T":
        # @PT / @UPT always runs; @!PT / @!UPT never does
        return Guard("never" if neg else "none")
    return Guard(m.group("kind"), int(m.group("idx")), neg)


def refuse_rows(function: str, texts: Sequence[str], rows: Iterable[int],
                addrs: Sequence[int],
                syscalls: Optional[Dict[int, int]] = None,
                jump_tables: Iterable[int] = (), carry: Iterable[str] = ()) -> None:
    """Refuse a row the copy cannot carry; ``syscalls`` (:func:`syscall_sites`), the proven
    ``jump_tables`` BRX rows and the roots in ``carry`` are carried."""
    syscalls = dict(syscalls or {})
    carried = set(syscalls) | set(syscalls.values())
    proven = {int(r) for r in jump_tables}
    rpc_spill = not any(root_of(t) in _RPC_AS_PC for t in texts)
    spill_rows, spill_why = (set(), {}) if rpc_spill else _rpc_spill_rows(texts, addrs)
    for i in rows:
        root = root_of(texts[i])
        if i in carried and root in ("CALL", "LEPC"):
            continue
        if i in proven and root in JUMP_TABLE_ROOTS:
            continue
        if root in _INDIRECT_ROOTS:
            why = ("an indirect branch (a jump table) whose targets no "
                   "EIATTR_INDIRECT_BRANCH_TARGETS record of the cubin proves, so "
                   "where it lands is unknown" if root in JUMP_TABLE_ROOTS else
                   "a jump through an absolute address (a register or a table of absolute "
                   "addresses), which the copy cannot redirect into its own rows: it redispatches "
                   "only a BRX/BRXU jump table, from the compiler's list of its targets")
            raise SasstraceError(
                "sasstrace_cfg_unresolved",
                f"function {function!r}: row {i} (0x{addrs[i]:x}, {texts[i].strip()!r}) is "
                f"{why}. Fix: trace the cubin ptxas wrote (its EIATTR_INDIRECT_BRANCH_TARGETS "
                "record lists a switch's targets), or a build without the indirect branch",
                detail={"function": function, "row": i, "text": texts[i]})
        if root == "CALL" and CARRIED_CALL_RE.match(texts[i].strip()):
            continue
        if root == "RET" and ret_rel_base(texts[i], function) is not None:
            continue
        if root == "RPCMOV" and (rpc_spill or i in spill_rows):
            continue
        if root == "RPCMOV" and root not in carry:
            user = next(k for k, t in enumerate(texts) if root_of(t) in _RPC_AS_PC)
            raise SasstraceError(
                "sasstrace_unsupported_row",
                f"function {function!r}: row {i} (0x{addrs[i]:x}, {texts[i].strip()!r}) is an RPCMOV the "
                f"instrumented copy cannot carry. The function also calls, returns or takes a pc (row {user}, "
                f"{texts[user].strip()!r}), so the return-PC register may hold a pc that names the original rows, "
                "and the copy carries an RPCMOV there only as half of a register parked in Rpc.LO and taken back "
                f"further down one straight run with nothing landing between; but {spill_why[i]}. Fix: give "
                "ptxas more registers (a larger -maxrregcount or __launch_bounds__), so it has no need to park "
                f"a value in Rpc, or trace a build without the local subroutine at row {user}",
                detail={"function": function, "row": i, "text": texts[i]})
        if root in UNSUPPORTED_ROOTS and root not in carry:
            code = ("sasstrace_call" if root in ("CALL", "CALLA", "CALLU",
                                                 "RET", "RETU", "LONGJMP")
                    else "sasstrace_unsupported_row")
            raise SasstraceError(
                code,
                f"function {function!r}: row {i} (0x{addrs[i]:x}, {texts[i].strip()!r}) is a "
                f"{root}, which the instrumented copy cannot carry (a callee or a PC-reading "
                "row would still name the original rows). Fix: trace a build without it",
                detail={"function": function, "row": i, "text": texts[i]})


#: rows that end a park's window: one that leaves the straight line, ends or traps a lane (_LEAVE_ROOTS), arms
#: or waits at a convergence barrier, or names the return-PC register or a pc
_RPC_WINDOW_ENDS = _LEAVE_ROOTS | {"BSSY", "BSYNC", "WARPSYNC", "ENDCOLLECTIVE", "LEPC", "RPCMOV"}


def _rpc_spill_rows(texts: Sequence[str], addrs: Sequence[int]) -> Tuple[Set[int], Dict[int, str]]:
    """The RPCMOV rows of ptxas's spill through the return-PC register in a function that also calls,
    returns or takes a pc (_RPC_AS_PC; a cluster-size read in a split-K GEMV), and for each other
    RPCMOV why it is not one. A spill is an unguarded ``RPCMOV.32 Rpc.LO, Rn`` and the first row below it of
    _RPC_WINDOW_ENDS, which must be an unguarded ``RPCMOV.32 Rm, Rpc.LO``, with no row after the park, up to
    that take, that a branch, a barrier's resume or a call's return lands on. Every lane that takes the
    register back then parked it on the rows just above, and no CALL writes it nor RET reads it between the
    two, so it carries only the parked value: the copy runs the pair as the original does. The other reader
    of Rpc is a trap's resume: an RTT in the function proves no pair, and a BPT.TRAP (``__trap()``) ends the
    kernel outside a debugger, so the pc it would resume at is no path of the traced run. A function with an
    indirect branch, whose landings this does not read, proves none."""
    rpcmov = [i for i, t in enumerate(texts) if root_of(t) == "RPCMOV"]
    if not rpcmov:
        return set(), {}
    from ..ktime.dualcopy import target_addr
    unread = next((k for k, t in enumerate(texts) if root_of(t) in _INDIRECT_ROOTS | {"RTT"}), None)
    if unread is not None:
        why = (f"the function's row {unread} ({texts[unread].strip()!r}) lands where this pairing does not "
               "read")
        return set(), {i: why for i in rpcmov}
    row_at = {a: i for i, a in enumerate(addrs)}
    landed = {row_at[a] for a in map(target_addr, texts) if a in row_at}
    landed |= {i + 1 for i, t in enumerate(texts) if root_of(t) == "CALL"}      # where each call returns
    out: Set[int] = set()
    why: Dict[int, str] = {}
    for p in rpcmov:
        if not _RPC_PARK_RE.match(texts[p].strip()):
            continue
        take = next((r for r in range(p + 1, len(texts)) if root_of(texts[r]) in _RPC_WINDOW_ENDS), None)
        land = next((k for k in range(p + 1, (take if take is not None else p) + 1) if k in landed), None)
        if take is None:
            why[p] = "no row below it takes the register back"
        elif not _RPC_TAKE_RE.match(texts[take].strip()):
            why[p] = (f"the first row below it that may leave the straight run, waits at a barrier or names a "
                      f"pc is row {take} ({texts[take].strip()!r}), not an unguarded RPCMOV.32 Rn, Rpc.LO")
        elif land is not None:
            why[p] = f"a branch, a barrier's resume or a call's return lands on row {land}, before its take"
        else:
            out |= {p, take}
    for i in rpcmov:
        if i not in out and i not in why:
            why[i] = "it is not an unguarded RPCMOV.32 Rpc.LO, Rn whose take is proven, nor such a take"
    return out, why


def classify_row(classify: Callable, text: str, row: int):
    """``classify(text)``, with sass_rw's GuessedRWError (a ruleless root) turned into a named refusal: a
    guessed write set cannot prove which registers the copy may take."""
    try:
        return classify(text)
    except RuntimeError as e:
        if type(e).__name__ != "GuessedRWError":
            raise
        raise SasstraceError(
            "sasstrace_unsupported_row",
            f"row {row} ({text.strip()!r}): its register read/write sets have no rule in "
            "sass_rw (the write set would be a guess, so neither its slots nor the fresh "
            "registers can be proven). Fix: an evidenced rule in "
            "sass-isa/tools/stall/sass_rw.py or a regenerated rw_synth.json.gz for the arch",
            detail={"row": row, "text": text,
                    "opcodes": list(getattr(e, "opcodes", []))}) from e


def named_units(texts: Sequence[str], classify: Callable) -> Dict[str, Set[int]]:
    """Every register unit the function names, per class, reads and writes alike, widths expanded. An
    unknown root over-claims (safe for "never named"); a ruleless one refuses."""
    out: Dict[str, Set[int]] = {"R": set(), "UR": set(), "P": set(), "UP": set()}
    for i, t in enumerate(texts):
        rw = classify_row(classify, t, i)
        for name in list(rw.reads) + list(rw.writes):
            for cls, rx in (("UR", _UR_RE), ("UP", _UP_RE), ("R", _R_RE),
                            ("P", _P_RE)):
                m = rx.match(name)
                if m:
                    out[cls].add(int(m.group(1)))
                    break
    return out


def slot_plan(texts: Sequence[str], rows: Iterable[int], classify: Callable,
              *, notes: Optional[List[str]] = None, ctrl: Optional[Sequence] = None,
              block_of: Optional[Sequence[int]] = None, cfg: Any = None,
              pairing: Optional[Dict[str, Any]] = None,
              jump_tables: Iterable[int] = ()) -> List[Slot]:
    """The slots of ``rows`` in row order (R, P, UR, UP), then the async captures (``AR``, placed at their
    waits). Without ``ctrl`` and ``block_of`` no async row pairs. ``pairing`` receives the plan summary's
    ``{"captured", "refused"}``."""
    rows = list(rows)
    if ctrl is not None and block_of is not None:
        pairs, refused = async_pairs(texts, classify, ctrl, block_of, cfg, jump_tables)
    else:
        pairs = {}
        refused = {i: "the plan was given no control words or CFG to pair it "
                      "with its wait" for i in rows
                   if root_of(texts[i]) in _GMMA_ROOTS | _TMEM_LOAD_ROOTS
                   | set(_UNPAIRED_ASYNC)}
    # the value at a wait is its last async writer's (a later chain MMA accumulates first)
    last: Dict[Tuple[int, int], int] = {}
    for m in sorted(pairs):
        p = pairs[m]
        for j, rs in ((m, p.regs),) + p.chain:
            for r in rs:
                last[(p.wait, r)] = max(last.get((p.wait, r), j), j)
    recorded = set(rows)
    out: List[Slot] = []
    captures: List[Slot] = []
    for i in rows:
        text = texts[i]
        if guard_of(text).kind == "never":
            continue                       # @!PT never runs: no record
        root = root_of(text)
        rw = classify_row(classify, text, i)
        if root in ASYNC_DEST_ROOTS or root.startswith(_ASYNC_PREFIXES):
            note = ("asynchronous destination: the value is complete only "
                    "after its wait row")
            p = pairs.get(i)
            if p is not None:
                mine = [r for r in p.regs if last[(p.wait, r)] == i]
                later = sorted({last[(p.wait, r)] for r in p.regs} - {i})
                unpaired = [j for j in later if j not in pairs]
                unrecorded = [j for j in later if j in pairs and j not in recorded]
                note = (f"asynchronous destination: its value is recorded at "
                        f"{p.how}, {p.at} that row")
                if later:
                    note += (f"; row(s) {later} accumulate into "
                             f"{'some of ' if mine else ''}the same registers "
                             f"before the wait, so the value there is theirs")
                if unpaired:
                    note += (f" (row(s) {unpaired} are not paired with the wait, "
                             f"so those registers are not captured)")
                if unrecorded:
                    note += (f" (row(s) {unrecorded} are outside the recorded range, "
                             f"so those registers are not captured: end the range "
                             f"past row {max(unrecorded)})")
                for r in mine:
                    captures.append(Slot(i, KIND_AR, r,
                                         f"value as of the wait at row {p.wait} (async "
                                         f"dest of row {i}), recorded {p.at} row {p.wait}",
                                         at=(p.wait, p.at)))
            elif i in refused:
                note += f"; not captured: {refused[i]}"
                if notes is not None:
                    notes.append(f"row {i} ({root}): asynchronous destination "
                                 f"not captured: {refused[i]}")
            out.append(Slot(i, KIND_NOTE, 0, note))
            continue
        if rw.unknown:
            if rw.writes or rw.reads:
                out.append(Slot(i, KIND_NOTE, 0, f"{root}: the write set is not modelled"))
                if notes is not None:
                    notes.append(f"row {i} ({root}): write set unknown; "
                                 f"recorded as a note only")
            continue
        rs, ps, urs, ups = [], [], [], []
        for name in rw.writes:
            if (m := _R_RE.match(name)):
                rs.append(int(m.group(1)))
            elif (m := _P_RE.match(name)):
                ps.append(int(m.group(1)))
            elif (m := _UR_RE.match(name)):
                urs.append(int(m.group(1)))
            elif (m := _UP_RE.match(name)):
                ups.append(int(m.group(1)))
        for r in sorted(rs):
            out.append(Slot(i, KIND_R, r))
        for p in sorted(ps):
            out.append(Slot(i, KIND_P, p))
        for u in sorted(urs):
            out.append(Slot(i, KIND_UR, u))
        for u in sorted(ups):
            out.append(Slot(i, KIND_UP, u,
                            "uniform predicate: recorded as written, value not captured in v1"))
    out.extend(captures)
    if pairing is not None:
        by: Dict[int, List[int]] = {}
        for s in captures:
            by.setdefault(s.row, []).append(s.reg)
        pairing["captured"] = [
            {"row": m, "wait": pairs[m].wait, "at": pairs[m].at,
             "regs": by.get(m, []),
             "value_of": sorted({last[(pairs[m].wait, r)] for r in pairs[m].regs})}
            for m in sorted(pairs) if m in recorded]
        pairing["refused"] = [{"row": m, "why": refused[m]} for m in sorted(refused) if m in recorded]
    return out


# Memory rows (docs/SASS_TRACE.md §3b): loads, stores, atomics and reductions in every space, shared-memory
# matrix moves and mbarrier rows, and the TMA and bulk-copy rows. ``reads: "memory"`` records their address
# and data registers before they run.
MEMORY_ROOTS = frozenset({
    "LD", "LDG", "LDL", "LDS", "LDSM", "LDGSTS", "ST", "STG", "STL", "STS", "STSM",
    "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "SYNCS", "STAS", "REDAS",
    "UTMALDG", "UTMASTG", "UTMAREDG", "UTMAPF", "UBLKCP", "UBLKRED", "UBLKPF"})
# The space each root addresses, for the roots whose one bracketed operand is an address the host can
# compute. LDGSTS and the bulk rows name two addresses (_TWO_ADDRESS); a TMA row names a descriptor, whose
# bytes §3d reads from its map instead.
_ADDRESS_SPACE = {
    **{r: "global" for r in ("LDG", "STG", "ATOMG", "REDG")},
    **{r: "generic" for r in ("LD", "ST", "ATOM", "RED")},
    **{r: "shared" for r in ("LDS", "STS", "ATOMS", "LDSM", "STSM", "SYNCS")},
    **{r: "local" for r in ("LDL", "STL")}}
# What a row does at its address, so an address map keeps reads and writes apart: an atomic, a reduction and
# an mbarrier row read and write the same bytes, and a bulk prefetch only brings them into L2.
_ACCESS = {**{r: "read" for r in ("LD", "LDG", "LDL", "LDS", "LDSM")},
           **{r: "write" for r in ("ST", "STG", "STL", "STS", "STSM")},
           **{r: "read-write" for r in ("ATOM", "ATOMG", "ATOMS", "RED", "REDG", "SYNCS")}}
# A 64-bit address register pair is the form of the global and generic spaces; a 32-bit sum of a register,
# a uniform register and an immediate is the form of the shared and local windows.
_WIDE_SPACES = ("global", "generic")
_DESC_RE = re.compile(r"\bdesc\[[^\]]*\]")
_CONST_RE = re.compile(r"\bc\[[^\]]*\]\s*\[[^\]]*\]")
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_TERM_R = re.compile(r"^R(Z|\d+)(\.64|\.U32)?$")
_TERM_UR = re.compile(r"^UR(Z|\d+)$")
_TERM_IMM = re.compile(r"^-?0x[0-9a-fA-F]+$")


def _reg_index(m) -> Optional[int]:
    """A matched register term's index, None for RZ / URZ."""
    return None if m.group(1) == "Z" else int(m.group(1))


# a row's guard, before its opcode
_GUARD_STRIP_RE = re.compile(r"^@!?U?P[0-7T]\s+")


def _implicit_pair(text: str, base: int, held: Optional[Iterable[str]]) -> bool:
    """Whether ``[Rn]`` is a 64-bit address pair that nvdisasm prints without ``.64`` (``ATOM.E.CAS ...
    [R30]`` on sm_103a). Every condition must hold, else the row shows registers and no address:
    the opcode carries ``.E``, the extended (64-bit) address; ``n`` is even; the row's read records,
    which come from the schema's reads, hold Rn and Rn+1; the text names Rn once, as the address; and
    no register operand outside the brackets can span Rn+1, taking any of them as wide as 256 bits
    (eight registers), because ``STG.128 [R2], R0`` reads R3 as store data, not as an address word."""
    if not held or base % 2:
        return False
    held = set(held)
    if f"R{base}" not in held or f"R{base + 1}" not in held:
        return False
    op = _GUARD_STRIP_RE.sub("", text.strip()).split(None, 1)[0]
    if "E" not in op.split(".")[1:]:
        return False
    regs = [int(r) for r in re.findall(r"(?<![A-Za-z0-9_])R(\d+)", text)]
    if regs.count(base) != 1:
        return False
    outside = re.sub(r"\[[^\]]*\]", " ", text)
    return not any(k <= base + 1 <= k + 7
                   for k in (int(r) for r in re.findall(r"(?<![A-Za-z0-9_])R(\d+)", outside)))


# The arches where a global or generic [Rn.U32+URm] adds the uniform pair URm+1:URm: the trace's own prologue
# reads its header that way there, and every trace on their GPUs read it right. On sm_80/86/87/89 the UR of
# that form is the memory descriptor (docs/SASS_TRACE.md §4), no part of the address.
UNIFORM_BASE_ARCHES = frozenset({"sm_90a", "sm_100a", "sm_103a", "sm_120a"})


def _operand_form(operand: str, space: str, text: str, held: Optional[Iterable[str]],
                  arch: Optional[str]) -> Tuple[Optional[dict], Optional[str]]:
    """One bracketed address operand's form in ``space`` (see :func:`address_form`), or ``(None, why)``."""
    terms = [t for t in operand.replace(" ", "").replace("-", "+-").split("+") if t]
    # the terms in order: an R (or RZ) first, then a UR (or URZ), then an immediate, each optional
    base: Optional[int] = None
    width = ""                                      # the R term's suffix: .64 a pair, .U32 zero-extended
    ur: Optional[int] = None
    imm = 0
    stage = 0
    for k, t in enumerate(terms):
        mr, mu, mi = _TERM_R.match(t), _TERM_UR.match(t), _TERM_IMM.match(t)
        if mr and stage == 0:
            base, width, stage = _reg_index(mr), mr.group(2) or "", 1
            if width == ".64" and base is None:
                return None, f"the address [{operand}] pairs RZ: no address"
        elif mu and stage <= 1:
            ur, stage = _reg_index(mu), 2           # URZ reads zero: no register
        elif mi and k == len(terms) - 1:
            imm, stage = int(t, 16), 3
        else:
            return None, (f"the address [{operand}] is not one of the forms the host computes "
                          "([Rn.64+imm], [Rn.U32+URm+imm], [Rn+URm+imm]): its registers are shown, no address")
    form = {"space": space, "operand": f"[{operand}]", "base": None if base is None else f"R{base}",
            "ur": None if ur is None else f"UR{ur}", "imm": imm}
    if space not in _WIDE_SPACES:
        if width:
            return None, (f"a {space} address [{operand}] read as a {width[1:]} register: not a form the host "
                          "computes, so no address")
        return {**form, "wide": False,
                "regs": ([f"R{base}"] if base is not None else []) + ([f"UR{ur}"] if ur is not None else [])}, None
    if ur is not None and width == ".U32":
        # a uniform base pair plus a zero-extended register (RZ: none) and the immediate, as ptxas spells a
        # generic load of a mapa address and as the trace's own prologue reads its buffer (LDG [R4.U32+UR2])
        if arch not in UNIFORM_BASE_ARCHES:
            return None, (f"a {space} address [{operand}] on {arch or 'an unnamed arch'}, where no trace has "
                          "shown that its UR is a base pair and not a descriptor: no address")
        pair = [f"UR{ur}", f"UR{ur + 1}"]
        terms_of = ([[f"R{base}"]] if base is not None else []) + [pair]
        return {**form, "wide": True, "regs": [n for t in terms_of for n in t], "terms": terms_of}, None
    if width == "" and ur is None and base is not None and _implicit_pair(text, base, held):
        width = ".64"
    if width != ".64" or ur is not None:
        return None, (f"a {space} address [{operand}] that is not a 64-bit register pair plus an immediate, "
                      "nor a uniform pair plus a 32-bit register: its registers are shown, no address")
    return {**form, "wide": True, "regs": [f"R{base}", f"R{base + 1}"]}, None


def address_form(text: str, held: Optional[Iterable[str]] = None,
                 arch: Optional[str] = None) -> Tuple[Optional[dict], Optional[str]]:
    """``(form, None)`` when the row is a memory row whose address the host computes exactly from the
    registers its read records hold, else ``(None, why)`` (``(None, None)`` for a row that is no memory row).

    The exact forms, in the global and generic spaces: ``[Rn.64+imm]`` (optionally behind ``desc[URx]``, the
    memory descriptor, which is no part of the address), a 64-bit pair plus the immediate; and
    ``[Rn.U32+URm+imm]`` (Rn may be RZ), the uniform pair URm+1:URm plus Rn zero-extended and the immediate,
    on ``arch`` in UNIFORM_BASE_ARCHES only.
    In the shared and local windows: ``[Rn+URm+imm]`` (any term absent, RZ / URZ reading zero), a 32-bit sum.
    ``form``: ``{space, operand, wide, base, ur, imm, regs, access, terms?, lanes?, more?}``. ``regs`` names
    the registers the address reads, in the read records' spelling (``R4``, ``UR6``); ``terms``, when there,
    groups them into the summands (two registers are a 64-bit pair, high second), else a wide form's regs are
    one pair and a window form's each one summand. ``access`` is read, write, read-write or prefetch;
    ``lanes``, for LDSM and STSM, counts the lanes from 0 that supply an address (8, 16 or 32). A row with a
    second address (LDGSTS, the bulk rows: :func:`_two_address_form`) lists its form in ``more``, or says in
    ``notes`` why that address has none. ``held``,
    the registers the row's read records hold, admits a global or generic ``[Rn+imm]`` the schema reads as a
    pair (:func:`_implicit_pair`). Anything else shows its registers and no address: a guess would read as a
    fact."""
    root = root_of(text)
    if root not in MEMORY_ROOTS:
        return None, None
    if root in _TWO_ADDRESS:
        return _two_address_form(text, root, held, arch)
    space = _ADDRESS_SPACE.get(root)
    if space is None:
        return None, (f"{root} is not a memory row whose address the host computes (it names a descriptor, "
                      "or another block's shared memory in the cluster): its registers are shown, no address")
    body = _CONST_RE.sub("", _DESC_RE.sub("", text))
    ops = _BRACKET_RE.findall(body)
    if len(ops) != 1:
        return None, (f"{len(ops)} bracketed operands, not one address: its registers are shown, "
                      "no address")
    form, why = _operand_form(ops[0].strip(), space, text, held, arch)
    if form is None:
        return None, why
    form["access"] = _ACCESS[root]
    # LDSM and STSM take one address from each of 8 lanes a matrix: .x1 (no count) 8 lanes, .2 16, .4 32
    if root in ("LDSM", "STSM"):
        mods = _GUARD_STRIP_RE.sub("", text.strip()).split(None, 1)[0].split(".")[1:]
        form["lanes"] = 32 if "4" in mods else 16 if "2" in mods else 8
    return form, None


# The bytes one lane's address names, by the row's width modifier: .U8/.S8 1, .U16/.S16 2, none 4, .64 (and
# an atomic's 64-bit types) 8, .128 16, .256 32 (sm_100 and later's LDG.E.ENL2.256 and STG.E.ENL2.256). An
# LDSM or STSM address names one 16-byte row of an 8x8 matrix of 16-bit elements (.16), and an mbarrier row
# (SYNCS) its 8-byte barrier.
_WIDTH = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "64": 8, "U64": 8, "S64": 8, "F64": 8, "128": 16, "256": 32}


def access_bytes(text: str) -> Optional[int]:
    """The bytes each lane's address names for a memory row with one address per lane (LDGSTS's two alike),
    or None for a width this reading does not know (two width modifiers, an LDSM of 8-bit elements, a bulk
    row, whose byte count is its form's ``size``)."""
    root = root_of(text)
    mods = _GUARD_STRIP_RE.sub("", text.strip()).split(None, 1)[0].split(".")[1:]
    if root == "SYNCS":
        return 8
    if root in ("LDSM", "STSM"):
        return 16 if "16" in mods else None
    if root not in _ACCESS and root != "LDGSTS":
        return None
    widths = {_WIDTH[m] for m in mods if m in _WIDTH}
    if len(widths) > 1:
        return None
    return widths.pop() if widths else 4


# The rows that name two addresses (docs/SASS_TRACE.md §3b). LDGSTS copies global bytes (its second operand)
# into shared memory (its first); a trailing predicate decides per lane whether the source is read (true) or
# zeros are written (false), checked where LDGSTS_PRED_ARCHES says. A bulk copy
# (UBLKCP.S.G, UBLKCP.G.S) moves the byte count in its last operand between shared and global memory, the
# destination first as its .S.G or .G.S names it; a bulk reduction (UBLKRED.G.S) combines shared bytes into
# global ones; UBLKPF.L2 brings global bytes into L2. A bulk row's operands are uniform registers: a global
# address is a pair, and a shared one a word (sm_120a builds of kv_scores_bulk and splitk_bulk).
_TWO_ADDRESS = frozenset({"LDGSTS", "UBLKCP", "UBLKRED", "UBLKPF"})
_BULK_SPACE = {"S": "shared", "G": "global"}
_BULK_RED_MODS = re.compile(r"^(ADD|MIN|MAX|INC|DEC|AND|OR|XOR|F16|F16x2|BF16|BF16x2|F32|F64|U32|S32|U64|S64|RN"
                            r"|FTZ)$")
_PRED_RE = re.compile(r"^!?P[0-6T]$")
# The arches where an LDGSTS's trailing predicate was seen to mean "the source is read" on silicon: on an RTX
# PRO 6000, conv1d_cp_async's predicated LDGSTS rows read x row max(t, 0) with src-size
# `t >= 0 ? 16 : 0`; every lane whose predicate was false named row 0 (t < 0, nothing read), and 640 lane
# executions whose predicate was true named the rows past it, which the kernel must read.
LDGSTS_PRED_ARCHES = frozenset({"sm_120a"})


def _two_address_form(text: str, root: str, held: Optional[Iterable[str]],
                      arch: Optional[str]) -> Tuple[Optional[dict], Optional[str]]:
    """The first operand's form with the second's in ``more`` (see :func:`address_form`), or ``(None, why)``."""
    never = f"{root}'s form here was never checked: its registers are shown, no address"
    body = _GUARD_STRIP_RE.sub("", _CONST_RE.sub("", _DESC_RE.sub("", text)).strip())
    head, _, rest = body.partition(" ")
    if root == "LDGSTS":
        ops = _BRACKET_RE.findall(rest)
        tail = rest[rest.rfind("]") + 1:].strip(" ;,") if "]" in rest else ""
        if len(ops) != 2 or (tail and not _PRED_RE.match(tail)):
            return None, never
        dst, why = _operand_form(ops[0].strip(), "shared", text, held, arch)
        if dst is None:
            return None, f"its shared destination: {why}"
        src, why = _operand_form(ops[1].strip(), "global", text, held, arch)
        if src is None:
            return None, f"its global source: {why}"
        dst["access"], src["access"] = "write", "read"
        if tail in ("", "PT"):
            return {**dst, "more": [src]}, None
        if tail == "!PT":
            return {**dst, "notes": [f"its global source {src['operand']} is never read (!PT): no address"]}, None
        if arch not in LDGSTS_PRED_ARCHES:
            return {**dst, "notes": [f"its global source {src['operand']} is read only where {tail} is true, "
                                     f"which no GPU run has checked on {arch or 'an unnamed arch'}: no address"]}, None
        # the source is read where the predicate, with its `!`, is true: the lane's bit of the predicate's
        # read record (a ballot), so the source needs that record too (reads "all" takes it)
        p = tail.lstrip("!")
        src = {**src, "regs": src["regs"] + [p], "terms": src.get("terms") or [list(src["regs"])],
               "pred": {"reg": p, "neg": tail.startswith("!")}}
        return {**dst, "more": [src]}, None
    mods = head.split(".")[1:]
    ops = [o.strip() for o in rest.rstrip(" ;").split(",") if o.strip()]
    if root == "UBLKPF":
        if mods != ["L2"] or len(ops) != 2:
            return None, never
        spaces, access = ["global"], ["prefetch"]
    else:
        direction = mods[:2]
        if (len(ops) != 3 or direction not in (["S", "G"], ["G", "S"])
                or (root == "UBLKCP" and mods[2:])
                or (root == "UBLKRED" and (direction != ["G", "S"] or not all(map(_BULK_RED_MODS.match, mods[2:]))))):
            return None, never
        spaces = [_BULK_SPACE[d] for d in direction]
        access = ["read-write" if root == "UBLKRED" else "write", "read"]
    # the byte count: a uniform register the read records hold, or an immediate
    size_ur, size_imm = _TERM_UR.match(ops[-1]), _TERM_IMM.match(ops[-1])
    if size_ur and _reg_index(size_ur) is not None:
        size: Any = ops[-1]
    elif size_imm:
        size = int(ops[-1], 16)
    else:
        return None, never
    forms = []
    for op, space, acc in zip(ops[:-1], spaces, access):
        m = _TERM_UR.match(op[1:-1].strip()) if op.startswith("[") and op.endswith("]") else None
        if not m or _reg_index(m) is None:
            return None, never
        u = _reg_index(m)
        regs = [f"UR{u}", f"UR{u + 1}"] if space == "global" else [f"UR{u}"]
        forms.append({"space": space, "operand": op, "base": None, "ur": f"UR{u}", "imm": 0,
                      "wide": space == "global", "regs": regs, "access": acc, "size": size})
    return ({**forms[0], "more": forms[1:]} if forms[1:] else forms[0]), None


# TMA rows (docs/SASS_TRACE.md §3d): ``ROOT.nD [URa], [URm]`` reads the tensor map at the generic address in
# URm:URm+1 and its coordinates from URa on: a load's after the shared tile and the mbarrier (URa+2..), a
# store's or reduction's after the shared tile (URa+1..), a prefetch's from URa (sm_90a, sm_100a, sm_103a and
# sm_120a builds). A trailing ``desc[URx]`` is an L2 cache hint and a multicast's trailing UR its
# block mask: neither changes the global bytes, nor do a reduction's operation, a multicast or a CTA pair.
TMA_OPS = {"UTMALDG": "load", "UTMASTG": "store", "UTMAREDG": "reduce", "UTMAPF": "prefetch"}
#: where an op's coordinates start, past URa: URa itself is the shared tile's address (a prefetch has none)
TMA_COORD0 = {"load": 2, "store": 1, "reduce": 1, "prefetch": 0}
_TMA_RANK_RE = re.compile(r"^([1-5])D$")
_TMA_PLAIN_MODS = frozenset({"L2", "ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR", "MULTICAST", "2CTA"})


def tma_form(text: str, held: Optional[Iterable[str]] = None) -> Tuple[Optional[dict], Optional[str]]:
    """``(form, None)`` for a TMA row whose map and coordinates the trace can read, ``(None, why)`` for one it
    cannot, ``(None, None)`` for any other row. ``form``: ``{op, rank, map, coords, im2col}``, registers in
    the read records' spelling; ``held``, the names the row's read records hold, must hold the map's pair
    and every coordinate. An im2col row's map is read too (its pixel box is not decoded)."""
    root = root_of(text)
    op = TMA_OPS.get(root)
    if op is None:
        return None, None
    body = _GUARD_STRIP_RE.sub("", text.strip())
    head, _, rest = body.partition(" ")
    mods = head.split(".")[1:]
    ranks = [int(m.group(1)) for m in map(_TMA_RANK_RE.match, mods) if m]
    if len(ranks) != 1:
        return None, f"{root} names no rank (1D to 5D): its map is not read"
    other = [m for m in mods if not _TMA_RANK_RE.match(m) and m not in _TMA_PLAIN_MODS | {"IM2COL"}]
    if other:
        return None, f"the .{'.'.join(other)} form was never checked: its map is not read"
    ops = [o.strip() for o in _DESC_RE.sub("", rest).rstrip(" ;").split(",") if o.strip()]
    if len(ops) < 2 or not ops[0].startswith("[") or not ops[1].startswith("["):
        return None, f"{root} without its two bracketed operands: its map is not read"
    if len(ops) > 2 + ("MULTICAST" in mods):
        return None, f"{root} with an operand never checked ({ops[2 + ('MULTICAST' in mods)]}): its map is not read"
    ma, mm = _TERM_UR.match(ops[0][1:-1].strip()), _TERM_UR.match(ops[1][1:-1].strip())
    if not (ma and mm) or _reg_index(ma) is None or _reg_index(mm) is None:
        return None, f"{root}'s operands {ops[0]} and {ops[1]} are not uniform registers: its map is not read"
    m, first = _reg_index(mm), _reg_index(ma) + TMA_COORD0[op]
    coords = [f"UR{first + k}" for k in range(ranks[0])]
    if held is not None:
        missing = [n for n in [f"UR{m}", f"UR{m + 1}"] + coords if n not in set(held)]
        if missing:
            return None, f"the read records lack {', '.join(missing)}: its map and coordinates are not read"
    return {"op": op, "rank": ranks[0], "map": f"UR{m}", "coords": coords, "im2col": "IM2COL" in mods}, None


def map_slots(texts: Sequence[str], reads: Sequence[Slot], profile: str) -> Tuple[List[Slot], Dict[int, str]]:
    """One map slot (model.KIND_MAP) for each TMA row among ``reads``' rows whose map the vector profile can
    read, and ``{row: why}`` for each TMA row it cannot. The record's loads run on every lane that runs the
    row, unguarded: a guarded row's map register may hold no address when the guard is false."""
    held: Dict[int, List[str]] = {}
    for s in reads:
        held.setdefault(s.row, []).append(s.name)
    out: List[Slot] = []
    notes: Dict[int, str] = {}
    for i in sorted(held):
        form, why = tma_form(texts[i], held[i])
        if form is None and why is None:
            continue
        if why is None and profile != PROFILE_VECTOR:
            why = f"the {profile} profile reads no tensor map (the vector profile does)"
        if why is None and guard_of(texts[i]).kind != "none":
            why = "a guarded TMA row: its map is not read, since a false guard may leave no address"
        if why is not None:
            notes[i] = why
            continue
        out.append(Slot(i, KIND_MAP, int(form["map"][2:])))
    return out, notes


def address_regs(text: str, held: Set[str], arch: Optional[str]) -> Set[str]:
    """The registers among ``held`` (a memory row's read names) that form its addresses: each exact form's
    ``regs`` (an LDGSTS source's predicate included) and a bulk row's byte-count register, or a TMA row's map
    pair, coordinates and shared tile (URa; a prefetch has none). A row with no exact form, or with an address
    its form leaves out (an LDGSTS source behind a predicate no GPU checked), keeps all of ``held``, so its
    registers are still shown."""
    form, _why = address_form(text, held, arch)
    if form is not None and not form.get("notes"):
        want: Set[str] = set()
        for f in [form, *(form.get("more") or ())]:
            want |= set(f.get("regs") or ())
            if isinstance(f.get("size"), str):
                want.add(f["size"])
        return want
    tma, _why = tma_form(text, held)
    if tma is not None:
        m = int(tma["map"][2:])
        return {tma["map"], f"UR{m + 1}", *tma["coords"], *({tma_tile(tma)} & set(held))}
    return set(held)


def tma_tile(form: dict) -> str:
    """A TMA form's URa, the shared tile's address (a prefetch's URa is its first coordinate instead)."""
    return f"UR{int(form['coords'][0][2:]) - TMA_COORD0[form['op']]}"


def read_slots(texts: Sequence[str], rows: Iterable[int], classify: Callable, mode: str,
               *, skip: Iterable[int] = (), arch: Optional[str] = None) -> List[Slot]:
    """The read slots of ``rows`` (docs/SASS_TRACE.md §3b), each recorded before its row runs: R, then P,
    then UR, by index. ``mode`` "memory" takes a memory row's R and UR reads (its address and its store or
    atomic data) without the ``desc[URx]`` memory descriptor; "address" (the address log, §3f) of those, and
    of its P reads, only :func:`address_regs` on ``arch``; "all" every R, P and UR read of every row; "none"
    nothing. The row's guard predicate is never one: the record's mask is its value. A row whose
    reads ``sass_rw`` does not model, an asynchronous row (a warpgroup MMA reads its accumulators while an
    earlier one may still write them, so a read beside it would race) and ``skip`` rows record no read."""
    if mode == READS_NONE:
        return []
    if mode not in (READS_MEMORY, READS_ALL, READS_ADDRESS):
        raise SasstraceError("sasstrace_selection", f"unknown reads mode {mode!r}")
    skip = set(skip)
    out: List[Slot] = []
    for i in rows:
        if i in skip:
            continue
        text = texts[i]
        guard = guard_of(text)
        if guard.kind == "never":
            continue
        root = root_of(text)
        if root in ASYNC_DEST_ROOTS or root.startswith(_ASYNC_PREFIXES):
            continue
        memory = root in MEMORY_ROOTS
        if mode != READS_ALL and not memory:
            continue
        rw = classify_row(classify, text, i)
        if rw.unknown:
            continue
        desc: Set[str] = set()
        if mode != READS_ALL:
            for m in re.finditer(r"\bdesc\[UR(\d+)\]", text):
                desc |= {f"UR{int(m.group(1))}", f"UR{int(m.group(1)) + 1}"}
        own_guard = f"P{guard.index}" if guard.kind == "P" else None
        names = [n for n in rw.reads if n not in desc and n != own_guard]
        if mode == READS_ADDRESS:
            keep = address_regs(text, set(names), arch)
            names = [n for n in names if n in keep]
        rs, ps, urs = [], [], []
        for name in names:
            if (m := _R_RE.match(name)):
                rs.append(int(m.group(1)))
            elif (m := _P_RE.match(name)) and mode != READS_MEMORY:
                ps.append(int(m.group(1)))
            elif (m := _UR_RE.match(name)):
                urs.append(int(m.group(1)))
        for r in sorted(set(rs)):
            out.append(Slot(i, KIND_IN_R, r))
        for p in sorted(set(ps)):
            out.append(Slot(i, KIND_IN_P, p))
        for u in sorted(set(urs)):
            out.append(Slot(i, KIND_IN_UR, u))
    return out


# The one jump-table form the copy redispatches: an optional vector-predicate guard, then BRX Rn imm or
# BRXU URn imm. A predicate operand or uniform guard was never seen for a switch, so it refuses.
_BRX_FORM_RE = re.compile(
    r"^(?:@(?P<neg>!?)(?P<gk>U?P)(?P<gi>[0-6T])\s+)?(?P<op>BRXU?)\s+"
    r"(?P<reg>U?R\d+)\s+(?P<imm>-?0x[0-9a-fA-F]+)\s*;?\s*$")


_UP_NAME_RE = re.compile(r"(?<![A-Za-z0-9_])UP([0-6])\b")
# the uniform-predicate bank operand (UR2UP UPR, UR10, 0x2): its immediate mask selects UPk
_UPR_RE = re.compile(r"(?<![A-Za-z0-9_])UPR\b")
_UPR_MASK_ROOTS = frozenset({"UR2UP", "R2UP", "UP2UR", "UP2R"})
_LAST_IMM_RE = re.compile(r",\s*(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")


def _named_ups(texts: Sequence[str]) -> Set[int]:
    """Uniform predicates any row names, directly or through the UPR bank operand (a non-immediate mask
    names all seven)."""
    out: Set[int] = set()
    for t in texts:
        out.update(int(m) for m in _UP_NAME_RE.findall(t))
        if _UPR_RE.search(t):
            # only the bank moves keep their mask as the last immediate;
            # any other row naming UPR names the whole bank
            m = (_LAST_IMM_RE.search(t.strip())
                 if root_of(t) in _UPR_MASK_ROOTS else None)
            mask = int(m.group(1), 0) if m else 0x7f
            out.update(k for k in range(7) if (mask >> k) & 1)
    return out


class JumpTable:
    """How the copy redispatches one proven jump table: ``cases`` are ``(entry as u32, target row)``;
    ``pred`` is the compare's predicate (P, or UP for a BRXU), dead on every successor and, for a UP, named
    by no row."""
    __slots__ = ("row", "guard", "uniform", "reg", "imm", "cases", "pred")

    def __init__(self, row: int, guard: Guard, uniform: bool, reg: str, imm: int,
                 cases: Sequence[Tuple[int, int]], pred: int):
        self.row, self.guard, self.uniform, self.reg = row, guard, uniform, reg
        self.imm, self.pred = imm, pred
        self.cases = tuple((int(e), int(t)) for e, t in cases)

    @property
    def pclass(self) -> str:
        return "UP" if self.uniform else "P"

    def record(self) -> dict:
        """The plan summary's entry for this table."""
        return {"row": self.row, "targets": [t for _e, t in self.cases],
                "entries": ["0x%x" % e for e, _t in self.cases],
                "predicate": f"{self.pclass}{self.pred}"}

    def __repr__(self) -> str:
        return f"JumpTable(row={self.row}, cases={len(self.cases)})"


def jump_table_dispatch(function: str, texts: Sequence[str], addrs: Sequence[int],
                        brx_targets: Dict[int, Sequence[int]],
                        live_into: Callable[[int], Iterable[str]],
                        uniform_branch: bool = True) -> Dict[int, JumpTable]:
    """``{BRX row: JumpTable}`` for every proven jump table, or the ``sasstrace_cfg_unresolved`` refusal.

    The copy cannot keep the BRX (its table names the original rows), so it compares the loaded entry with
    each case's: a BRX lands on ``pc + 16 + imm + entry``, so the entry for target ``t`` is
    ``t - (pc + 16) - imm``, distinct per target, and its low 32 bits name the case (ptxas sign-fills the
    high word). ``live_into(row)``: units live into a row; ``uniform_branch``: a branch can read a UP."""
    out: Dict[int, JumpTable] = {}
    for b in sorted(brx_targets):
        text = texts[b].strip()
        targets = sorted({int(t) for t in brx_targets[b]})

        def refuse(why: str) -> None:
            raise SasstraceError(
                "sasstrace_cfg_unresolved",
                f"function {function!r}: the jump table at row {b} (0x{addrs[b]:x}, {text!r}) "
                f"{why}. SASS trace follows a jump table by comparing the loaded entry against "
                "each case's and branching to that case's copy (the copy cannot keep the BRX: "
                "its table names the original rows). Fix: trace a build without this jump table",
                detail={"function": function, "row": b, "text": texts[b], "why": why})

        root = root_of(text)
        if root not in JUMP_TABLE_ROOTS:
            refuse(f"is a {root}: what its register holds for each target is not "
                   f"modelled, so the copy cannot rebuild its dispatch (only BRX and BRXU)")
        m = _BRX_FORM_RE.match(text)
        if m is None:
            refuse("is not in the form BRX Rn imm / BRXU URn imm under an optional "
                   "vector-predicate guard")
        uniform = m.group("op") == "BRXU"
        reg = m.group("reg")
        if uniform != reg.startswith("UR"):
            refuse(f"names {reg}, not the {'uniform' if uniform else 'vector'} "
                   f"register its root reads")
        guard = guard_of(text)
        if guard.kind == "UP":
            refuse("is guarded by a uniform predicate, a form the dispatch does "
                   "not branch around")
        if uniform and not uniform_branch:
            refuse("is a BRXU, whose dispatch branches on a uniform predicate, "
                   "and no branch on this arch reads one")
        if not targets:
            refuse("has no proven target")
        imm = int(m.group("imm"), 16)
        pc = int(addrs[b])
        cases = []
        for t in targets:
            e = int(addrs[t]) - (pc + 16) - imm
            if not -(1 << 31) <= e < (1 << 31):
                refuse(f"lands on row {t} through an entry ({e:#x}) that does not "
                       f"fit the table's 32-bit word")
            cases.append((e & 0xffffffff, t))
        # dead on every successor: each case head, and a guarded BRX's fall-through
        succ = sorted(set(targets) | ({b + 1} if guard.kind == "P"
                                      and b + 1 < len(texts) else set()))
        live = set()
        for t in succ:
            live |= set(live_into(t))
        pclass = "UP" if uniform else "P"
        if uniform:
            # a UP is one per warp: lanes on another path would see the compare, which liveness cannot
            # show, so take a UP no row names
            live |= {f"UP{k}" for k in _named_ups(texts)}
        pred = next((k for k in range(7) if f"{pclass}{k}" not in live), None)
        if pred is None:
            refuse(f"has every {pclass} register live after it (rows {succ[:8]})"
                   + (" or named by the function (a uniform predicate is shared "
                      "by the warp's lanes on every path)" if uniform else "")
                   + ", so the dispatch's compare has no predicate to write")
        out[b] = JumpTable(b, guard, uniform, reg, imm, cases, pred)
    return out

"""D19 THE SPILL: STL/LDL slots in the thread's own stack frame, where a
capture site has too few dead registers (docs/KTIME_PLAN.md D19).

the maintainer's ruling: no register raise, ever; spill to local memory
with STL/LDL only where it is needed; direct and hang share ONE spill
mechanism and as much placement code as possible; off by default
(``spill: true``, CLI ``--spill``, ``KTIME_SPILL=1``); the messages name it.

THE FRAME. Each spilled register gets a 4-byte slot ``[R1 - S + 4k]``
(``offset``), below R1, the ABI stack pointer the entry sets: R1 + F (F the
kernel's ``EIATTR_FRAME_SIZE`` before the build, ``frame_size``) is the
stack pointer the entry loaded, the top of the thread's stack, and the
stack lies below it; no spill window holds a CALL, so no callee frame is
live below R1 there. S is the bytes of the most slots any point of the plan
holds at once, rounded up to ``FRAME_ALIGN`` (``frame_bytes``); slots are
reused wherever their windows do not overlap. The growth is ``cuda-edit frame-grow`` (cudaparsers
``Cubin::grow_frame_size``: the frame record and the stack the kernel
declares, EIATTR_MIN_STACK_SIZE, by the same bytes), run on the cubin the
shards are built from, before the dump, as the declared register count is
(``driver.cubin_io.grow_frame``).

THE PLACER (``choose``): a function of the site (the slots ``lo``..``hi`` its
rows take), what the caller's allocation needs (``alloc``: it is retried with
victims made free), the liveness (``fl``) and the keep-outs (``KeepOut``);
nothing of a capture mode. Only when the caller's allocation fails on dead
registers:

* VICTIMS: R units busy at the site only because they are LIVE (never one
  the site's rows see written, held by an in-flight read, R1, the budget's
  reserve, a bound unit, a return address, a waived pair's guard slice, or
  one another point holds there), whose value is settled where its STL goes
  (``ready``), untouched by kernel rows between the site's own rows, ranked
  by how far their next access is (D17's longest-free rule);
* ``STL [R1-S+4k], Rv`` as EARLY as the victim's last write allows
  (``stl_slot``), ``LDL Rv, [R1-S+4k]`` right behind the site's closing
  wait, its write barrier waited on as LATE as possible, right in front of
  the victim's next access at the latest (``wait_slot``). Every row arms and
  waits the site's own scoreboard index; a slide stops at a row that names
  it, a collective, control flow or a branch target;
* FIRST CUT (sound under today's rules, no restore contract): no STL or LDL
  row inside a waived pair's window (``rsi_core.pristine_waiver
  .pair_window``), no victim in a waived two-guard pair's guard slice
  (``guard_slice``), no site before the entry's R1 setup or inside a callee,
  and none at all unless the entry block's last write of R1 is unconditional
  (no guard, or ``@PT``), so it runs on every lane.
  A site that cannot meet them stays not timed, by name.

A SCHEDULED caller (``keep_out(scheduled=True)``): SASS trace's copy, whose
rows are all free rows the scheduler of record fills. ktime pins its rows, so
it must place every wait itself; the scheduler gives a scheduled caller's STL
and LDL the waits their operands need. So there R1 counts as set from right
behind the entry's last write of it (a constant load the scheduler orders
before every reader, unconditional as for ktime), nothing slides (the STL
sits right in front of the site's rows and the LDL right behind them), and
no reuse window binds, because the copy carries no ``.reuse``. A victim must still be settled where
its STL goes (``ready``), because a value can be in flight past any wait the
scheduler can place (a warpgroup MMA's accumulator lands at its
WARPGROUP.DEPBAR row). The other keep-outs hold as for ktime.
"""
from __future__ import annotations

import bisect
import os
import struct
import weakref
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..ktime.model import KtimeError, row_ref, rows_list
from .sites import row_bits, slot_reused, unit_bit, units_bits

#: the bytes of one spill slot (one 32-bit R)
SLOT_BYTES = 4
#: the growth of a frame is a multiple of this (cuda-edit FRAME_GROW_ALIGN):
#: the frame keeps its 16-byte alignment class (ptxas addresses its own
#: spills with STL.128 [R1+...])
FRAME_ALIGN = 16
#: EIATTR_FRAME_SIZE (cudaparsers nvinfo.rs)
EIATTR_FRAME_SIZE = 0x11
#: EIFMT_SVAL: a sized payload
_EIFMT_SVAL = 4


def frame_bytes(slots: int) -> int:
    """S: the bytes ``slots`` 4-byte slots take, rounded up to FRAME_ALIGN
    (0 for none)."""
    n = int(slots) * SLOT_BYTES
    return -(-n // FRAME_ALIGN) * FRAME_ALIGN


def _symbol_index(cubin: bytes, function: str) -> Optional[int]:
    """The ``.symtab`` index of ``function``, or None."""
    from ..ktime.driver import elf_section
    tab = elf_section(cubin, ".symtab")
    strs = elf_section(cubin, ".strtab")
    if not tab or not strs:
        return None
    t = cubin[tab[0]:tab[0] + tab[1]]
    s = cubin[strs[0]:strs[0] + strs[1]]
    want = function.encode()
    for i in range(len(t) // 24):
        name = struct.unpack_from("<I", t, 24 * i)[0]
        end = s.find(b"\x00", name)
        if end >= 0 and s[name:end] == want:
            return i
    return None


#: EIATTR_MIN_STACK_SIZE (cudaparsers nvinfo.rs): the stack the kernel
#: declares (its frame and the deepest callee's stack); what cuobjdump
#: reads as STACK
EIATTR_MIN_STACK_SIZE = 0x12
#: the stack a thread gets by default (cudaLimitStackSize, 1 KiB): past it the
#: driver must enlarge every thread's stack for the launch, which no spill
#: run has measured yet, so a build that grows the stack past it warns
DEFAULT_STACK_BYTES = 1024


def frame_size(cubin: bytes, function: str) -> int:
    """F: ``function``'s ``EIATTR_FRAME_SIZE`` in the global ``.nv.info``
    (symbol index, bytes), read off the cubin's bytes. Refuses
    ``ktime_no_budget`` when it cannot be read: no symbol, no record, two
    records that disagree, or an attribute stream this reader cannot walk
    (a spill slot's address would be a guess)."""
    return _kernel_attr(cubin, function, EIATTR_FRAME_SIZE, "EIATTR_FRAME_SIZE",
                        "stack frame")


def min_stack_size(cubin: bytes, function: str) -> int:
    """``function``'s ``EIATTR_MIN_STACK_SIZE`` (the stack it declares), read
    as ``frame_size`` reads the frame; refuses the same way (the build
    grows it with the frame: with none, the slots' backing would rest on
    nothing the kernel declares)."""
    return _kernel_attr(cubin, function, EIATTR_MIN_STACK_SIZE,
                        "EIATTR_MIN_STACK_SIZE", "declared stack")


def _kernel_attr(cubin: bytes, function: str, attr_id: int, name: str,
                 what: str) -> int:
    from ..ktime.driver import elf_section

    def refuse(why: str) -> KtimeError:
        return KtimeError(
            "ktime_no_budget",
            f"spill: the kernel's {what} ({name}) cannot be read: {why}, so "
            f"the spill slots' room would be a guess. Fix: drop 'spill'",
            {"reason": "frame_unread", "attr": name, "function": function})
    sym = _symbol_index(cubin, function)
    if sym is None:
        raise refuse(f"no symbol {function!r} in .symtab")
    info = elf_section(cubin, ".nv.info")
    if not info:
        raise refuse("the cubin has no .nv.info section")
    data = cubin[info[0]:info[0] + info[1]]
    i, got = 0, set()
    while i < len(data):
        if i + 4 > len(data):
            raise refuse(f"a truncated attribute at .nv.info+{i:#x}")
        fmt, attr = data[i], data[i + 1]
        if fmt == _EIFMT_SVAL:
            size = struct.unpack_from("<H", data, i + 2)[0]
            if i + 4 + size > len(data):
                raise refuse(f"a truncated attribute at .nv.info+{i:#x}")
            if attr == attr_id and size >= 8:
                s, v = struct.unpack_from("<II", data, i + 4)
                if s == sym:
                    got.add(int(v))
            i += 4 + size
        elif fmt in (1, 2, 3):          # NVAL / BVAL / HVAL: the value is inline
            i += 4
        else:
            raise refuse(f"an unknown attribute format {fmt} at .nv.info+{i:#x}")
    if not got:
        raise refuse(f"no {name} record for {function!r}")
    if len(got) > 1:
        raise refuse(f"{len(got)} {name} records for {function!r} "
                     f"disagree ({sorted(got)})")
    return got.pop()


# ---------------------------------------------------------------------------
# the knob
# ---------------------------------------------------------------------------

#: the process default of the request key ``spill`` (off unless "1")
SPILL_ENV = "KTIME_SPILL"
#: the capture modes a spill places for (hang: D19 step 3, not yet)
SPILL_MODES = ("direct",)


def env_on() -> bool:
    """``KTIME_SPILL=1``: spill where a request does not say."""
    return (os.environ.get(SPILL_ENV) or "").strip() == "1"


def validate(value, capture_mode: Optional[str] = None) -> Optional[bool]:
    """The request key ``spill``: None (the process default, ``KTIME_SPILL``)
    or a bool, never coerced; ``true`` outside the modes it places for
    refuses by name (when the mode is given)."""
    if value is None:
        return None
    if type(value) is not bool:
        raise KtimeError("ktime_selection",
                         f"spill must be true or false, not {value!r}",
                         {"option": "spill", "value": value})
    if value and capture_mode is not None and capture_mode not in SPILL_MODES:
        raise KtimeError(
            "ktime_selection",
            f"spill (D19: STL/LDL slots where a site has too few dead "
            f"registers) places for capture_mode {', '.join(SPILL_MODES)} "
            f"only, not {capture_mode!r} (hang mode: not yet)",
            {"option": "spill", "value": value, "capture_mode": capture_mode})
    return value


def resolve(value: Optional[bool], capture_mode: Optional[str] = None) -> bool:
    """Is the spill on for this build: the request's ``spill``, else
    ``KTIME_SPILL=1``, and only in the modes it places for."""
    if capture_mode is not None and capture_mode not in SPILL_MODES:
        return False
    return bool(value) if value is not None else env_on()


# ---------------------------------------------------------------------------
# the keep-outs
# ---------------------------------------------------------------------------

#: the cycles a fixed-latency kernel write of a victim keeps before an STL
#: reads it with no kernel read between, for a writer on a SHORT_PIPES pipe
#: (direct.DEFAULT_FLOOR: the conservative floor of a row whose latency is
#: not tabled)
READY_FLOOR = 12
#: the pipes (``rsi_core.pristine_waiver.pipe_resolver``, the scheduler of
#: record's catalog) whose fixed-latency results land within READY_FLOOR
#: cycles. A fixed-latency writer on any other pipe (an MMA on the tensor
#: pipe, fixed latency since sm_80 at ~20-35 cycles; FP64; XU) is settled
#: only by a kernel read since, never by cycles
SHORT_PIPES = frozenset({"pipe_alu", "pipe_fma", "pipe_fmaheavy"})
#: readers whose read proves nothing about the register file: an MMA may
#: take its accumulator by forwarding
NO_PROOF_PIPES = frozenset({"pipe_tensor"})
#: the most registers one site spills
MAX_VICTIMS = 6
#: the most allocations one site tries with a victim set
MAX_TRIES = 48
#: the most candidates of one site whose STL and wait slots are worked out
#: (best ranked first)
MAX_PLACED = 24
#: the most kernel rows an STL slides ahead of its site, or an LDL's wait
#: behind it: the LSU round trip is ~20-40 cycles, so a longer slide buys
#: nothing and costs planning time
SLIDE_ROWS = 64


@dataclass(frozen=True)
class SpillFacts:
    """What a spill needs of the function, read once by the build: F, the
    rows of the waived pairs' windows and the units of their guard slices
    (``windows_read`` False: not read, the knob-off hint's dry run; True with
    none: no waiver may arm, so none to read), or why no site of the
    function may spill."""
    frame: int
    window_rows: FrozenSet[int] = frozenset()
    guard_names: FrozenSet[str] = frozenset()
    windows_read: bool = True
    why_off: Optional[str] = None
    #: the rows only a CALL reaches (the call-free CFG's unreachable rows:
    #: ``driver.shardplan.spill_facts_of``); None: read them off ``succ`` instead
    callee_rows: Optional[FrozenSet[int]] = None


def callee_rows(facts) -> FrozenSet[int]:
    """Rows only a CALL reaches: reachable over ``facts.cfg_calls`` but not over the CFG of
    record, where a CALL.REL only falls through."""
    calls = getattr(facts, "cfg_calls", None)
    cfg = getattr(facts, "cfg", None)
    if calls is None or cfg is None:
        return frozenset()

    def reach(g):
        seen, todo = {g.block_of[0]}, [g.block_of[0]]
        while todo:
            for v, _k in g.succ.get(todo.pop(), ()):
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        return {i for b in seen for i in range(*g.blocks[b])}
    return frozenset(reach(calls) - reach(cfg))


@dataclass
class KeepOut:
    """``SpillFacts`` plus what the placer reads of one function's plan: the
    first slot where R1 is proven set (None: never), the rows only a CALL
    reaches, the control words, the scoreboard dataflow (``sites.sb_live``),
    the DEPBAR indices and the return-address units per row (D13)."""
    facts: SpillFacts
    r1_slot: Optional[int]
    callee_rows: FrozenSet[int]
    ctrl: Sequence
    live: Tuple[Sequence[int], Sequence[int]]
    banned: FrozenSet[int]
    forbid: Optional[Sequence[int]]
    guard_bits: int
    stalls: Sequence[int]
    why_off: Optional[str] = None
    #: per R unit: the rows that read or write it, in order, and per row
    #: ACC_READ / ACC_WRITE (``_access``)
    acc_rows: Dict[int, List[int]] = field(default_factory=dict)
    acc_kind: Dict[int, List[int]] = field(default_factory=dict)
    #: cyc[i]: the kernel's issue cycles of rows 0..i-1 (its stalls)
    cyc: List[int] = field(default_factory=list)
    #: the opcode's pipe (``rsi_core.pristine_waiver.pipe_resolver`` of the
    #: function's arch); None: every fixed-latency writer is long
    pipe_of: Optional[Callable[[str], Optional[str]]] = None
    #: per R unit: does some fixed-latency write of it sit on a long pipe
    #: (``_long_writer``, memo)
    long_w: Dict[int, bool] = field(default_factory=dict)
    #: R1's last write (the entry block's) and the write barrier it arms
    #: (None: fixed latency): past it, a slot where that barrier is free of
    #: events has R1 loaded on every path, whatever ``r1_slot`` says
    r1_last: Optional[int] = None
    r1_bar: Optional[int] = None
    #: the caller's rows are free rows the scheduler of record fills (the
    #: module's SCHEDULED caller): R1 is set behind its last write, and no
    #: slide or reuse window applies
    scheduled: bool = False

    @property
    def frame(self) -> int:
        return self.facts.frame


ACC_READ, ACC_WRITE = 1, 2


def _access(fl, ko: "KeepOut") -> None:
    """Index every R unit's kernel accesses (regflow's read and write sets,
    every width), once per function: the placer's queries are bisections."""
    base = fl._prog_mod.CLASS_BASE["R"]
    size = fl._prog_mod.CLASS_SIZE["R"]
    mask = (1 << size) - 1
    rows: Dict[int, List[int]] = {}
    kind: Dict[int, List[int]] = {}
    for r in range(fl.n):
        rd = (fl.reads_at(r) >> base) & mask
        wr = (fl.writes_at(r) >> base) & mask
        both = rd | wr
        while both:
            low = both & -both
            v = low.bit_length() - 1
            rows.setdefault(v, []).append(r)
            kind.setdefault(v, []).append((ACC_READ if rd & low else 0)
                                          | (ACC_WRITE if wr & low else 0))
            both ^= low
    ko.acc_rows, ko.acc_kind = rows, kind
    cyc = [0]
    for x in ko.stalls:
        cyc.append(cyc[-1] + int(x))
    ko.cyc = cyc


def _next_access(ko: "KeepOut", v: int, row: int, end: int) -> Optional[int]:
    """The first row in ``row``..``end - 1`` that touches ``R{v}``, or None."""
    rows = ko.acc_rows.get(v) or ()
    i = bisect.bisect_left(rows, row)
    return rows[i] if i < len(rows) and rows[i] < end else None


def slot_pos(slot: int) -> Tuple[int, str]:
    """``(row, position)`` of a slot: before row r is 2r, after it 2r+1."""
    return slot // 2, ("after" if slot % 2 else "before")


def _held_at(ko: KeepOut, p: int) -> int:
    """The scoreboard indices a kernel event may hold at slot ``p``."""
    r = p // 2
    return int(ko.live[1][r] if p % 2 else ko.live[0][r])


# keep_out's last answers: a direct plan asks for the same keep-outs once for every point it
# places alone (a homeless point's own plan), and each answer walks the whole function, about
# 0.2 s at 33K rows (156 asks took 36 s of a 110 s plan). An entry holds its row inputs and
# answer strongly but the function analysis weakly, and it is dropped the moment that analysis
# dies, so a warm worker keeps no finished op's rows alive through this memo.
_KEEP_OUT_MEMO: List[tuple] = []
_KEEP_OUT_MEMO_MAX = 2


def _forget_keep_outs(dead_program_ref) -> None:
    """Drop the memo's entries of a function analysis that has just been freed. Whole-list
    assignment, so a lookup walking a snapshot of the memo is never disturbed by it."""
    _KEEP_OUT_MEMO[:] = [e for e in _KEEP_OUT_MEMO if e[0] is not dead_program_ref]


def keep_out(fl, facts: SpillFacts, *, ctrl, live, banned, succ,
             forbid=None, scheduled: bool = False) -> KeepOut:
    """:func:`_keep_out`, answered again from memory for the same function analysis (``fl``'s
    program, which every budget view of it shares), the same ``facts`` and row inputs (by
    identity) and equal ``banned``, ``forbid`` and ``scheduled``. The KeepOut is never changed
    after it is made, beyond its own ``long_w`` memo."""
    program = getattr(fl, "program", None)
    key = (frozenset(banned), None if forbid is None else tuple(forbid), bool(scheduled))
    refs = (facts, ctrl, live, succ)
    if program is not None:
        for entry in tuple(_KEEP_OUT_MEMO):
            p, r, k, ko = entry
            if p() is program and k == key and all(a is b for a, b in zip(r, refs)):
                _KEEP_OUT_MEMO[:] = ([entry] + [e for e in _KEEP_OUT_MEMO
                                                if e is not entry])[:_KEEP_OUT_MEMO_MAX]
                return ko
    ko = _keep_out(fl, facts, ctrl=ctrl, live=live, banned=banned, succ=succ,
                   forbid=forbid, scheduled=scheduled)
    try:
        prog = weakref.ref(program, _forget_keep_outs) if program is not None else None
    except TypeError:            # an analysis that cannot be held weakly is never remembered
        prog = None
    if prog is not None:
        _KEEP_OUT_MEMO[:] = [(prog, refs, key, ko), *_KEEP_OUT_MEMO][:_KEEP_OUT_MEMO_MAX]
    return ko


def _keep_out(fl, facts: SpillFacts, *, ctrl, live, banned, succ,
              forbid=None, scheduled: bool = False) -> KeepOut:
    """The function's keep-outs (D19 FIRST CUT) for ``fl``'s rows: where R1
    is set (every row that writes it outside a callee must be in the entry
    block, the last of them unconditional, and an STL may go only where R1's
    value is proven settled, ``ready``), the rows only a CALL reaches
    (``succ``: row successors), the guard slices' units. ``scheduled``: the
    caller's rows are free rows the scheduler of record fills (the module's
    SCHEDULED caller)."""
    n = fl.n
    reach = [False] * n
    todo = [0] if n else []
    while todo:
        r = todo.pop()
        if reach[r]:
            continue
        reach[r] = True
        todo.extend(x for x in (succ[r] if succ is not None else ())
                    if 0 <= x < n and not reach[x])
    callee = (frozenset(facts.callee_rows) if facts.callee_rows is not None
              else frozenset(r for r in range(n) if not reach[r]))
    stalls = (tuple(fl._stalls) if getattr(fl, "_stalls", None) is not None
              else tuple(int(c[0]) for c in ctrl))
    ko = KeepOut(facts=facts, r1_slot=None, callee_rows=callee, ctrl=ctrl,
                 live=live, banned=frozenset(banned), forbid=forbid,
                 guard_bits=units_bits(fl, facts.guard_names), stalls=stalls,
                 why_off=facts.why_off, scheduled=bool(scheduled))
    if ko.why_off is not None:
        return ko
    _access(fl, ko)
    try:
        from rsi_core import pristine_waiver as _pw
        ko.pipe_of = _pw.pipe_resolver(fl.arch)
    except Exception:                                   # noqa: BLE001 - all long
        ko.pipe_of = None
    if succ is None:
        ko.why_off = "the control flow is incomplete"
        return ko
    if 0 in fl.branch_targets:
        ko.why_off = (f"{row_ref(0)} is a branch target, so the entry's R1 "
                      f"setup runs again")
        return ko
    b1 = unit_bit(fl, "R", 1)
    writes = [r for r in range(n) if r not in callee and fl.writes_at(r) & b1]
    entry = fl.cfg.block_of[0]
    s0, e0 = fl.cfg.blocks[entry]
    away = [r for r in writes if fl.cfg.block_of[r] != entry]
    if away:
        ko.why_off = (f"R1 (the stack pointer) is written outside the entry "
                      f"block, at {rows_list(away[:4])}")
        return ko
    if not writes:
        ko.why_off = "no row of the entry block sets R1 (the stack pointer)"
        return ko
    last = max(writes)
    if not fl.program.insts[last].kill & b1:
        # A predicated write (@P0, or the never-running @!PT) may leave R1 unset
        # on some lanes, and then a slot's address would be whatever R1 held
        #. Only an unconditional last write (no guard, or @PT)
        # proves the value every site reads; in the entry block, which every
        # site runs behind, it dominates them all.
        ko.why_off = (f"R1 (the stack pointer) is last written at "
                      f"{row_ref(last)} ({fl.program.texts[last].strip()!r}) "
                      f"under a predicate, so no row is proven to load it")
        return ko
    # the first slot of the entry block, past its last R1 write, where R1 is
    # settled; a site in a later block runs after the whole entry block
    ko.r1_last = last
    wb = ko.ctrl[ko.r1_last][2]
    ko.r1_bar = int(wb) if 0 <= wb < 6 else None
    if ko.scheduled:
        # the scheduler orders the STL and LDL behind R1's load, wherever they go
        ko.r1_slot = 2 * ko.r1_last + 1
        return ko
    for p in range(2 * ko.r1_last + 1, 2 * e0):
        if ready(fl, ko, 1, p):
            ko.r1_slot = p
            break
    return ko


def r1_ok(ko: KeepOut, p: int) -> bool:
    """Is R1 (the stack pointer an STL or LDL reads) proven set at slot
    ``p``: at or past ``r1_slot``, or past the entry's last R1 write where
    the barrier that write arms holds no event (sb_live: on every path)."""
    if ko.r1_slot is not None and p >= ko.r1_slot:
        return True
    return (ko.r1_last is not None and ko.r1_bar is not None
            and p > 2 * ko.r1_last + 1
            and not _held_at(ko, p) >> ko.r1_bar & 1)


def ready(fl, ko: KeepOut, v: int, p: int) -> bool:
    """Is ``R{v}``'s value settled in the register at slot ``p``, so an STL
    there reads the kernel's value? In ``p``'s block: the row in front of
    ``p`` nearest to it that touches the register only READS it (a read
    after its last write, made right by the kernel's own control words);
    else its last write there is fixed-latency and READY_FLOOR cycles back
    (the issue gaps up to the row in front of ``p``, whose own stall a gift
    may take), or scoreboarded and its write barrier free of events at
    ``p``; with no access in the block, no event may be pending at ``p``
    and READY_FLOOR cycles lie behind the block's first row."""
    last = (p - 1) // 2
    if last < 0:
        return False
    s, _e = fl.cfg.blocks[fl.cfg.block_of[p // 2]]
    if last < s:
        return False
    rows = ko.acc_rows.get(v) or ()
    kinds = ko.acc_kind.get(v) or ()
    i = bisect.bisect_right(rows, last) - 1
    while i >= 0 and rows[i] >= s:
        g = rows[i]
        if not kinds[i] & ACC_WRITE:
            if _pipe(fl, ko, g) in NO_PROOF_PIPES:
                i -= 1                  # an MMA's read: no proof, look further
                continue
            return True
        wb = ko.ctrl[g][2]
        if 0 <= wb < 6:
            return not (_held_at(ko, p) >> wb & 1)
        if _pipe(fl, ko, g) not in SHORT_PIPES:
            return False                # an MMA, FP64, XU: settled by a read only
        return ko.cyc[last] - ko.cyc[g] >= READY_FLOOR
    # no write in the block: every write of it anywhere is scoreboarded (no
    # event pending here) or short (READY_FLOOR cycles behind the block's
    # first row)
    return (not _long_writer(fl, ko, v) and _held_at(ko, p) == 0
            and ko.cyc[last] - ko.cyc[s] >= READY_FLOOR)


def _pipe(fl, ko: KeepOut, g: int) -> Optional[str]:
    if ko.pipe_of is None:
        return None
    try:
        return ko.pipe_of(fl.program.texts[g])
    except Exception:                                   # noqa: BLE001 - unknown: long
        return None


def _long_writer(fl, ko: KeepOut, v: int) -> bool:
    """Does some fixed-latency write of ``R{v}`` (no write barrier) sit on a
    pipe outside SHORT_PIPES, anywhere in the function?"""
    got = ko.long_w.get(v)
    if got is None:
        got = any(k & ACC_WRITE and not 0 <= ko.ctrl[g][2] < 6
                  and _pipe(fl, ko, g) not in SHORT_PIPES
                  for g, k in zip(ko.acc_rows.get(v) or (), ko.acc_kind.get(v) or ()))
        ko.long_w[v] = got
    return got


def _inside(ko: KeepOut, p: int) -> bool:
    """Would a row of ours at slot ``p`` sit inside a waived pair's window
    (its rows on both sides of ``p`` are window rows)?"""
    w = ko.facts.window_rows
    return bool(w) and (p - 1) // 2 in w and (p + 1) // 2 in w


def _cf(fl, g: int) -> bool:
    from ..ktime.liveness import CF_ROOTS as _CF_ROOTS
    from .sites import stops_walk
    root = fl.program.insts[g].root
    return root in _CF_ROOTS or stops_walk(root)


def _names_sb(ko: KeepOut, g: int, sb: int) -> bool:
    c = ko.ctrl[g]
    return (sb in (c[2], c[3]) or bool(c[4] >> sb & 1)
            or bool((ko.live[0][g] | ko.live[1][g]) >> sb & 1))


def stl_slot(fl, ko: KeepOut, v: int, lo: int, sb: int,
             claims_busy: Callable[[int, int], int]) -> Optional[int]:
    """Where the STL of ``R{v}`` goes for a site whose first row is at slot
    ``lo``: the EARLIEST slot of the block, at most SLIDE_ROWS kernel rows
    ahead, from which the value is settled (``ready``), past which no
    kernel row writes it, and whose rows up to the site name no barrier or
    wait of index ``sb`` (it holds the store's read), are no collective,
    control flow or branch target, hold no return address in it, and
    another point's rows do not hold it; never inside a waived window, a
    reuse window (the STL reads GPRs), or before R1 is set. ``lo`` itself
    (the STL right in front of the site's rows) when no earlier slot is;
    None when neither is. A scheduled caller's STL never slides."""
    bit = unit_bit(fl, "R", v)

    def ok_at(p: int) -> bool:
        return (r1_ok(ko, p) and not _inside(ko, p) and ready(fl, ko, v, p)
                and (ko.scheduled or not slot_reused(fl, p)))
    best = lo if ok_at(lo) else None
    if ko.scheduled:
        return best
    s, _e = fl.cfg.blocks[fl.cfg.block_of[lo // 2]]
    g = (lo - 1) // 2
    floor = max(s, g - SLIDE_ROWS + 1)
    while g >= floor:
        if (fl.writes_at(g) & bit or _cf(fl, g) or _names_sb(ko, g, sb)
                or row_bits(ko.forbid, g) & bit or g in fl.branch_targets
                or claims_busy(2 * g, lo) & bit or not r1_ok(ko, 2 * g)
                or not ready(fl, ko, v, 2 * g)):
            break
        if ok_at(2 * g):
            best = 2 * g
        g -= 1
    return best


def wait_slot(fl, ko: KeepOut, v: int, hi: int, sb: int,
              claims_busy: Callable[[int, int], int]) -> Optional[int]:
    """Where the wait on the LDL of ``R{v}`` goes, the LDL itself right
    behind the site's last row (slot ``hi``): as LATE as the block lets it,
    past every kernel row that neither reads nor writes the victim, names
    no barrier or wait of ``sb``, is no collective, control flow or branch
    target and holds no return address in it, and no other point's rows
    hold it; right in front of the first row that touches it at the latest.
    None: right behind the LDL, always for a scheduled caller, whose waits
    the scheduler sets."""
    if ko.scheduled:
        return None
    bit = unit_bit(fl, "R", v)
    g0 = (hi + 1) // 2
    _s, e = fl.cfg.blocks[fl.cfg.block_of[hi // 2]]
    g = g0
    stop = min(e, g0 + SLIDE_ROWS)
    while g < stop:
        if ((fl.reads_at(g) | fl.writes_at(g)) & bit or _cf(fl, g)
                or g in fl.branch_targets or _names_sb(ko, g, sb)
                or (row_bits(ko.forbid, g) | row_bits(ko.forbid, g + 1)) & bit
                or claims_busy(hi, 2 * g + 1) & bit):
            break
        g += 1
    if g == g0:
        return None
    if g < e:
        return 2 * g
    # the whole rest of the block: behind its last row (no control flow,
    # or the walk would have stopped in front of it)
    return 2 * (e - 1) + 1


# ---------------------------------------------------------------------------
# the slots
# ---------------------------------------------------------------------------

class Book:
    """The plan's frame slots: one per spilled register over its window
    (slots of the program, inclusive); a slot is reused by a window that
    overlaps none of its others. ``slots`` is the most taken at once."""

    def __init__(self):
        self.held: List[Tuple[int, int, int]] = []
        self.sites = 0
        self.victims = 0

    def take(self, lo: int, hi: int) -> int:
        busy = {k for a, b, k in self.held if a <= hi and lo <= b}
        k = next(i for i in range(len(busy) + 1) if i not in busy)
        self.held.append((lo, hi, k))
        return k

    @property
    def slots(self) -> int:
        return 1 + max((k for _a, _b, k in self.held), default=-1)

    def snapshot(self):
        return (list(self.held), self.sites, self.victims)

    def restore(self, snap) -> None:
        self.held, self.sites, self.victims = list(snap[0]), snap[1], snap[2]


class SpillPlan:
    """A plan's spill state: the keep-outs (``KeepOut``) and the frame slots'
    ``Book``. ``on`` False places no spill; a point's refusal only says what
    ``spill: true`` would try. The keep-outs are read the first time a site
    needs them: a plan no site of which runs short of dead registers pays
    nothing for them. ktime's direct capture keeps one on its DirectPlan and
    SASS trace's dead profile one per plan."""

    def __init__(self, make_ko, book, on: bool, frame: int):
        self._make_ko = make_ko
        self._ko = None
        self.book = book
        self.on = bool(on)
        self.frame = int(frame)  # F, the kernel's frame before the build

    @property
    def ko(self):
        if self._ko is None:
            if self._make_ko is None:
                raise KtimeError("ktime_sched_verify",
                                 "D19: the spill's keep-outs were asked for "
                                 "after planning (a fault in ktime)")
            self._ko = self._make_ko()
            self._make_ko = None
        return self._ko

    def __getstate__(self):
        # The attempt memo pickles a plan; the rows read only the book and the frame, so the
        # factory and the keep-outs stay out of the record.
        st = dict(self.__dict__)
        st["_make_ko"] = None
        st["_ko"] = None
        return st

    def summary(self) -> dict:
        b = self.book
        nbytes = frame_bytes(b.slots)
        why = self._ko.why_off if self._ko is not None else None
        return {"sites": b.sites, "registers": b.victims, "slots": b.slots,
                "bytes": nbytes, "frame_before": self.frame,
                "frame_after": self.frame + nbytes,
                **({"why_off": why} if why else {})}


def offset(nbytes: int, k: int) -> int:
    """The byte offset from R1 of slot ``k`` among ``nbytes`` (S, the bytes
    the build grows the stack by): ``-S + 4k``, below R1. R1 + F is the
    stack pointer the entry loaded, the top of the thread's local stack;
    the stack (MIN_STACK_SIZE, grown by S) lies below it, and with no CALL
    in any spill window no callee frame is live below R1, so [R1 - S, R1)
    is the spill's."""
    off = -int(nbytes) + SLOT_BYTES * int(k)
    if not -int(nbytes) <= off <= -SLOT_BYTES:
        raise KtimeError("ktime_sched_verify",
                         f"spill slot {k} lies outside the {nbytes} bytes the "
                         f"stack grows by (a fault in ktime)")
    return off


def address(off: int) -> str:
    """nvdisasm's spelling of the local address ``R1 + off``: ``[R1]``,
    ``[R1+0x10]``, and for a negative offset ``[R1+-0x10]``."""
    if off == 0:
        return "[R1]"
    return f"[R1+{hex(off)}]" if off > 0 else f"[R1+-{hex(-off)}]"


#: ``address``'s spelling as a pattern, for a reader of the rows that ship (SASS trace's dead gate):
#: group 1 is the signed hex offset, absent for ``[R1]``
ADDRESS_RE = r"\[R1(?:\+(-?0x[0-9a-fA-F]+))?\]"


def stl_text(nbytes: int, k: int, reg: int) -> str:
    """The STL of ``R{reg}`` to slot ``k`` (``offset``), in nvdisasm's
    spelling."""
    return f"STL {address(offset(nbytes, k))}, R{int(reg)}"


def ldl_text(nbytes: int, k: int, reg: int) -> str:
    """The LDL of slot ``k`` back into ``R{reg}``, in nvdisasm's spelling."""
    return f"LDL R{int(reg)}, {address(offset(nbytes, k))}"


# ---------------------------------------------------------------------------
# the placer
# ---------------------------------------------------------------------------

@dataclass
class Victim:
    """One spilled register of a site: its frame slot and where its STL and
    the LDL's wait go (slots; None: right in front of / behind the site's
    own rows)."""
    reg: int
    slot: int
    stl: Optional[int]
    wait: Optional[int]

    def record(self) -> dict:
        return {"reg": self.reg, "slot": self.slot,
                "stl": list(slot_pos(self.stl)) if self.stl is not None else None,
                "wait": list(slot_pos(self.wait)) if self.wait is not None else None}


def site_why(fl, ko: KeepOut, lo: int, hi: int) -> Optional[str]:
    """Why no register of a site at slots ``lo``..``hi`` may spill (the
    function's own why, a callee, before R1 is set, an LDL inside a waived
    window), or None."""
    if ko.why_off is not None:
        return ko.why_off
    rows = range(lo // 2, hi // 2 + 1)
    if any(r in ko.callee_rows for r in rows):
        return "the site is inside a callee (a CALL moves R1)"
    # the kernel rows between the site's own rows (a store deferred past a
    # reuse window) lie inside every window of the site (a
    # deferred store crossed a BAR.SYNC)
    inner = [g for g in range((lo + 1) // 2, (hi - 1) // 2 + 1)
             if _cf(fl, g) or (g in fl.branch_targets and 2 * g > lo)]
    if inner:
        return (f"the site's rows span {row_ref(inner[0])} "
                f"({fl.program.insts[inner[0]].root}), which no spill window "
                f"may hold")
    if not r1_ok(ko, lo):
        return ("R1 (the stack pointer) is not proven loaded here: the site "
                "comes before the entry's R1 setup settles")
    if _inside(ko, hi):
        return "the LDL would sit inside a waived pair's window"
    if not ko.scheduled and slot_reused(fl, hi):
        return "the LDL would sit inside a reuse window"
    return None


def candidates(fl, ko: KeepOut, lo: int, hi: int, busy: int, extra_hard: int,
               explain: Optional[str] = None) -> Tuple[List[int], Dict[str, int]]:
    """The registers a site at slots ``lo``..``hi`` may spill, best first:
    the farthest next access in the block (D17's longest-free rule; none in
    the block ranks past every row of it). ``([reg], {reason: count})`` of
    the live ones that may not. Cheap filters only: the STL and wait slots
    are the placer's (``choose``). ``explain`` (the words for the caller's
    ``extra_hard`` registers): the counts also hold every register the hard
    set keeps out, by reason; None leaves them out, as ktime's refusals
    always have."""
    from .sites import PRIOR_WRITES
    rows = range(lo // 2, hi // 2 + 1)
    li, lo_ = fl.liveness.live_in, fl.liveness.live_out
    live = own = held = ret = prior = 0
    for r in rows:
        live |= li[r] | lo_[r]
        own |= fl.writes_at(r)
        held |= fl.held_before[r] | fl.held_after[r]
        ret |= row_bits(ko.forbid, r) | row_bits(ko.forbid, r + 1)
    for r in range(lo // 2 - 1, max(-1, lo // 2 - 1 - PRIOR_WRITES), -1):
        prior |= fl.writes_at(r)
    hard = (busy & ~live) | int(extra_hard) | ko.guard_bits | own | held | ret | prior
    free_now = set(fl.free_units("R", busy))
    _s, e = fl.cfg.blocks[fl.cfg.block_of[hi // 2]]
    g0 = (hi + 1) // 2
    inner0, inner1 = (lo + 1) // 2, (hi - 1) // 2 + 1
    out, skipped = [], {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1
    if explain is not None:
        # the first reason that holds names a register the hard set keeps out
        reasons = ((own, "written by the site's own row"),
                   (held, "held by an in-flight read (the no-aging hold set)"),
                   (prior, f"written by the {PRIOR_WRITES} rows ahead of the site"),
                   (ret, "holding a return address"),
                   (ko.guard_bits, "in a waived pair's guard slice"),
                   (int(extra_hard), explain),
                   (busy & ~live, "busy here though not live"))
        for v in fl.free_units("R", 0):
            bit = unit_bit(fl, "R", v)
            if v not in free_now and hard & bit:
                skip(next(w for m, w in reasons if m & bit))
    for v in fl.free_units("R", hard):
        if v in free_now:
            continue
        if inner1 > inner0 and _next_access(ko, v, inner0, inner1) is not None:
            skip("touched between the site's rows")
            continue
        if not ready(fl, ko, v, lo):
            skip("not settled at the site")
            continue
        f = _next_access(ko, v, g0, e)
        out.append(((f if f is not None else e + 1) - g0, v))
    out.sort(key=lambda c: (-c[0], c[1]))
    return [v for _d, v in out], skipped


def hint(fl, ko: KeepOut, *, lo: int, hi: int, busy: int,
         extra_hard: int) -> str:
    """The knob-off clause of a site refused for registers: what ``spill:
    true`` would try there, from the cheap filters alone (``candidates``:
    no slot walk, no allocation, no waived window read), so a plan with the
    knob off spends next to nothing on it."""
    why = site_why(fl, ko, lo, hi)
    if why is None:
        ranked, skipped = candidates(fl, ko, lo, hi, busy, extra_hard)
        if ranked:
            return (f"`spill: true` may time it, spilling up to "
                    f"{min(MAX_VICTIMS, len(ranked))} of the {len(ranked)} live "
                    f"register(s) here that may spill to the stack around the "
                    f"site (an STL/LDL pair each)")
        why = "no live register here may spill" + (
            " (" + "; ".join(f"{n} {w}" for w, n in sorted(skipped.items())) + ")"
            if skipped else "")
    return f"spill: true would not time it either ({why})"


def _victim_sets(dead: set, cands: List[int], kmax: int):
    """Victim sets, fewest first: every single candidate in rank order,
    then the k best, and each even pair the dead registers and the
    candidates complete, filled with the best others."""
    pool = set(cands)
    rank = {v: i for i, v in enumerate(cands)}
    for k in range(1, min(kmax, len(cands)) + 1):
        if k == 1:
            for c in cands:
                yield [c]
            continue
        yield cands[:k]
        pairs = []
        for e in range(0, 256, 2):
            both = (e, e + 1)
            miss = [u for u in both if u not in dead]
            if miss and all(u in pool for u in miss) and len(miss) <= k \
                    and all(u in dead or u in pool for u in both):
                pairs.append((max(rank[u] for u in miss), miss))
        for _r, miss in sorted(pairs):
            rest = [c for c in cands if c not in miss][:k - len(miss)]
            yield miss + rest


def choose(fl, ko: KeepOut, book: Book, *, lo: int, hi: int,
           busy: int, extra_hard: int, alloc: Callable[[int], object],
           used: Callable[[object], int], sb: int,
           claims_busy: Callable[[int, int], int],
           kmax: int = MAX_VICTIMS, explain: Optional[str] = None):
    """The spill fallback of a site whose allocation failed on dead
    registers: ``alloc(bits)`` retries it with the units ``bits`` made free
    (None: still no room; it must change nothing then), ``used(result)``
    names the units the result takes. The best MAX_PLACED candidates get
    their STL and wait slots (``stl_slot``, ``wait_slot``; one with no STL
    slot drops out); then the fewest victims first (``_victim_sets``): the
    first set that allocates wins, and its victims are the units the result
    takes of it; ``book`` takes their slots. -> ``(result, [Victim])`` or
    ``(None, why)``. ``sb`` and ``claims_busy`` (the site's scoreboard index
    and the units other points hold over a span) stop the slides only, so a
    scheduled caller's (``ko.scheduled``) are never read. ``explain``
    (``candidates``): the why counts the registers the hard set keeps out
    too, and a why where no set makes room carries the counts as well."""
    why = site_why(fl, ko, lo, hi)
    if why is not None:
        return None, why
    ranked, skipped = candidates(fl, ko, lo, hi, busy, extra_hard, explain)
    pos: Dict[int, Tuple[int, Optional[int]]] = {}
    for v in ranked[:MAX_PLACED]:
        stl = stl_slot(fl, ko, v, lo, sb, claims_busy)
        if stl is None:
            skipped["no slot for its STL"] = skipped.get("no slot for its STL", 0) + 1
            continue
        wait = wait_slot(fl, ko, v, hi, sb, claims_busy)
        pos[v] = (None if stl == lo else stl, wait)
    order = [v for v in ranked if v in pos]
    if not order:
        detail = "; ".join(f"{n} {w}" for w, n in sorted(skipped.items()))
        return None, ("no live register here may spill"
                      + (f" ({detail})" if detail else ""))
    dead = set(fl.free_units("R", busy))
    tried = set()
    for vs in _victim_sets(dead, order, kmax):
        key = frozenset(vs)
        if key in tried:
            continue
        tried.add(key)
        if len(tried) > MAX_TRIES:
            break
        bits = 0
        for v in vs:
            bits |= unit_bit(fl, "R", v)
        got = alloc(bits)
        if got is None:
            continue
        take = used(got) & bits
        vic = []
        for v in vs:
            if not take & unit_bit(fl, "R", v):
                continue
            stl, wait = pos[v]
            k = book.take(stl if stl is not None else lo,
                          wait if wait is not None else hi)
            vic.append(Victim(reg=v, slot=k, stl=stl, wait=wait))
        if vic:
            book.sites += 1
            book.victims += len(vic)
        return got, vic
    detail = "; ".join(f"{n} {w}" for w, n in sorted(skipped.items()))
    return None, (f"{len(order)} live register(s) could spill here and no "
                  f"set of up to {min(kmax, len(order))} makes room"
                  + (f" ({detail})" if explain is not None and detail else ""))

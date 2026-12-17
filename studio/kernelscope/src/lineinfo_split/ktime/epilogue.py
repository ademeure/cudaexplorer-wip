"""ktime exit epilogue: the store block a warp runs before it leaves.

The epilogue is the only place ktime touches memory. Its rows are SCHED and sit after
the last user row, so their schedule cannot perturb the measurement. The address math
bakes the launch shape as immediates; the runner refuses any other launch.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from . import spell as _spell
from .model import (
    FILE_HEADER, FLAG_SENTINEL_ZERO, HEADER_COUNT_WORD, META_WORDS, RING_FOLD_STALL,
    RING_POLICY_EARLY, RING_STORAGE_GLOBAL, RING_TAG_BITS, RING_WAIT_MAX,
    STG_B2B, STORAGE_R, STORAGE_STORE, STS_B2B, STS_DATA_FEED, STS_UADDR_FEED,
    UALU_RAW_STALL, UALU_TAIL_STALL, UALU_WIDE_STALL, UNIFORM_PAIR_STALL, UR_BASE_STG_ARCHES,
    KtimeError, KtimePlan, PlannedPoint, RingBatch, RingPlan, SmemRingPlan,
    cs2r_to_iadd3_raw, cs2r_to_iadd3_waw, point_homes, ring_data_feed,
    ring_fold_raw_stalls, ring_uaddr_feed, rows_list, slot0_offset,
    ur_move_to_ualu_stall, vimnmx_to_lea_waw)

# The global timer (one ns time base across SMs) is read with S2UR right after each clock
# CS2R and before any store: behind a backed-up store queue a later read came up to ~200 ns
# late. Clock first, then timer, at both ends, so the fixed offset cancels.
GLOBALTIMER_SR = "SR_GLOBALTIMERLO"
# "off" builds a detailed capture with no entry timer, so an A/B can price it.
ENTRY_TIMER_ENV = "KTIME_ENTRY_TIMER"

# sm_100a NANOSLEEP: a 0x20000 ns request delivers ~222 us.
NANOSLEEP_REQ = 0x20000
NANOSLEEP_DELIVERED_NS = 222_000

# USTGR assembles its immediate only with bit 5 set, so a base reaches 8 words at
# 4*k - 0x20 and bases step 0x20 apart (a 0x40 step wrote into the next warp's slot).
WORDS_PER_BASE = 8
BASE_STEP = 4 * WORDS_PER_BASE
BASE_LEAD = 0x20

USTGR = "USTGR.E.NA.STRONG.GPU"


@dataclass
class EpilogueKit:
    """Registers the epilogue may use; all dead at the EXIT row (the caller proves it)."""
    r_tmp: int
    ur_base: int  # even UR pair: the store base
    ur_t: int
    ur_one: int
    up: Optional[int] = None  # vote result; a vector P where the arch has no uniform branch
    vote_p: bool = False  # the vote lands in a vector P on an arch that branches on UPs (exitkit)
    # THE UP SAVE: no UP is free at the guarded warp-uniform EXITs, so each such site saves
    # every UP in ``ur_save`` before its vote (``up`` is then a live UP) and restores them on
    # the path where the warp stays (exit_site_rows).
    up_saved: bool = False
    ur_save: Optional[int] = None
    # THE P SAVE: in counted mode no UP is free that no row touches and no P is dead at the
    # sites, so each counting site saves the live vector P ``up`` in ``r_save`` before its
    # completion test and restores it where the lanes stay (_counting_site_rows).
    p_saved: bool = False
    r_save: Optional[int] = None
    ur_rem: Optional[int] = None  # lanes still in the warp, when an EXIT is not warp-uniform
    # ((row, P), ...), for each counting site whose ballot needs several guards at once (a
    # copy in front of a guarded branch onto a guarded EXIT, a branch on a UP), the vector P dead
    # at its row that its PLOP3s join them in (join_rows)
    p_join: tuple = ()
    # Unit holding the entry global timer, kept untouched to the exit block; None = none.
    gt_entry: Optional[str] = None
    gt_entry_why: Optional[str] = None
    ur_clk_entry: Optional[int] = None  # The entry clock
    ur_exit: Optional[int] = None
    # Store path: per store width, the data registers' segment bases.
    r_banks: tuple = ()
    store_bits: int = 0
    r_addr: Optional[int] = None
    p: Optional[int] = None
    desc_bank: Optional[int] = None
    store_cache: str = "normal"
    ur_clk: Optional[int] = None
    # Lanes copy: (s1, s2, s3, pair[, quad]) scratch and a second and third predicate.
    r_spare: tuple = ()
    p2: Optional[int] = None
    p3: Optional[int] = None
    # Multi-lane active fast exit path: 5 (4-lane) or 6 (8-lane) free vector predicates, plus up
    # to 4 clean non-bank single registers dead at exits for hoisted r_lane / r_vote scratch.
    p_lanes: tuple = ()
    r_fast_scratch: tuple = ()
    # Counted mode: the atomic's count, kept for the head and tail rank stores.
    r_rank: Optional[int] = None
    r_aux: Optional[int] = None
    # The timer may share the temporary address high word: their uses do not overlap.
    r_timer: Optional[int] = None
    r_exit_clock: Optional[int] = None
    r_exit_addr: Optional[int] = None
    r_stamp: Optional[int] = None  # even R whose high half is r_timer: clock+timer in one store
    r_keep: tuple = ()  # kept from every stamp home so the block finds its temporaries
    address_bias: int = 0  # bytes folded from slot setup into store immediates
    # c[0x0] offset of the memory descriptor every block store names: on DESC_STORE_ARCHES,
    # and on sm_80/sm_89, where a store without desc[URn] reads the assembler's default pair.
    mem_desc: Optional[int] = None
    # The slot claim is ATOMG naming that descriptor (sm_80/sm_89's ATOM reads a hidden
    # pair and has no descriptor form). Set with mem_desc there only; sm_103a keeps ATOM.
    desc_atom: bool = False
    # Fewest banks a 256-bit join needs; 0 = never (B300 measured no gain from joins).
    join_banks: int = 0
    # Registers a kernel store still reads (its read barrier armed): banks, which the rotation
    # takes last, and an address pair or scratch.
    r_held_user: frozenset = frozenset()
    # The pinned exit stamp's wait when it writes a scratch a last store still reads.
    exit_clock_wait: int = 0

    @property
    def wide(self) -> bool:
        return bool(self.r_banks)
    # The scoreboard the user program sets least; shared-memory rings prefer it, immediate rings avoid it.
    sb: int = 5


def _row(text, control=None, ledger=None):
    """control None = SCHED. ``ledger``: nvdisasm's text when it differs from the assembler's."""
    r = {"sass": text, "control": control}
    if ledger is not None:
        r["ledger"] = ledger
    return r


def _r_addr(reg: int, off: int = 0) -> tuple[str, str]:
    """(assembler form, nvdisasm form): nvdisasm prints the implicit ``+URZ``."""
    tail = _imm(off) if off else ""
    return f"[R{reg}.64{tail}]", f"[R{reg}.64+URZ{tail}]"


def _st_addr(kit: EpilogueKit, reg: Optional[int], off: int = 0) -> tuple[str, str]:
    if reg is None and kit.mem_desc is None:
        text = f"[RZ.U32+UR{kit.ur_base}{_imm(off) if off else ''}]"
        return text, text
    if kit.mem_desc is None:
        return _r_addr(reg, off)
    text = f"desc[UR{kit.ur_base}][R{reg}.64{_imm(off) if off else ''}]"
    return text, text


def _stg(kit: EpilogueKit, width: str = "") -> str:
    """The opcode of an exit-block store narrower than 256 bits (``store_cache``). Evict-first marks it
    ``.EF``, as nvcc spells ``st.global.cs`` on every arch, and measured at a plain store's cost (the
    "ef" ablation). Evict-last has no form here: a narrow STG's ``.EL`` is the L1 hint, so only the 256-bit store's L2
    field takes it (``_store_row``)."""
    return "STG.E" + (".EF" if kit.store_cache == "evict-first" else "") + width


def _slot_claim_row(kit: EpilogueKit, a: int, off: int) -> dict:
    """The counted slot claim: add one at ``[Ra.64+off]``, the old count to ``r_rank``.
    With ``desc_atom`` it is the ATOMG naming the pair ``mem_desc`` loaded."""
    pk, rk, rt = kit.p, kit.r_rank, kit.r_tmp
    if kit.desc_atom:
        if kit.mem_desc is None:
            raise KtimeError(
                "ktime_sched_verify",
                "the slot claim names the descriptor (desc_atom) but the kit "
                "loads none (mem_desc unset; driver bug)")
        addr = f"desc[UR{kit.ur_base}][R{a}.64{_imm(off) if off else ''}]"
        return _row(f"@P{pk} ATOMG.E.ADD.STRONG.GPU PT, R{rk}, {addr}, R{rt}")
    asm_addr, dis_addr = _r_addr(a, off)
    return _row(f"@P{pk} ATOM.E.ADD.STRONG.GPU PT, R{rk}, {asm_addr}, R{rt}",
                ledger=f"@P{pk} ATOM.E.ADD.STRONG.GPU PT, R{rk}, {dis_addr}, "
                       f"R{rt}")


def mem_desc_rows(kit: EpilogueKit, arch: str) -> list[dict]:
    """On sm_80/sm_89 (``desc_atom``) the block's STGs and its slot claim's ATOMG read the pair
    this load writes, and ship ptxas's word, whose text names no pair (regplan.ptxas_desc_rows).
    KernelBox names the pair in the scheduler's texts from those words, so the scheduler of
    record holds each reader to its own floor, and the pin is a second guard: the load is
    pinned at inline SASS's ``hidden_desc.pin(arch)`` (stall 3, 4 on sm_80), at least NVIDIA's
    own spacing from a descriptor load to its first reader on both arches. So every later row,
    each STG and the ATOMG among them, issues at least that late, and no row of the block
    writes the pair again."""
    if kit.mem_desc is None:
        return []
    control = None
    if kit.desc_atom:
        from ..inline_sass.hidden_desc import pin
        control = pin(arch)
    return [_row(f"LDCU.64 UR{kit.ur_base}, c[0x0][{hex(kit.mem_desc)}]", control)]


def pinned_ctrl(stall, *, yld=None, wr=7, rd=7, wait=0) -> dict:
    """A pinned control word; the yield defaults to the scheduler's (1 for stalls 1..11)."""
    if yld is None:
        yld = 1 if 1 <= stall <= 11 else 0
    return {"stall": int(stall), "yield": int(yld), "wr_barrier": wr,
            "rd_barrier": rd, "wait_mask": wait}


def ustgr_ctrl(sb: int) -> dict:
    return pinned_ctrl(2, yld=0, rd=sb)


def wait_ctrl(sb: int) -> dict:
    return pinned_ctrl(1, yld=0, wait=1 << sb)


def word_imm(word: int) -> int:
    return 4 * (word % WORDS_PER_BASE) - BASE_LEAD


def _imm(v: int) -> str:
    """nvdisasm spelling, which the redump must match byte for byte."""
    return f"+{hex(v)}" if v >= 0 else f"+-{hex(-v)}"


def nanosleep_rows(settle_ns: int, g_p: str = "") -> list[dict]:
    n = max(0, -(-int(settle_ns) // NANOSLEEP_DELIVERED_NS))
    # NANOSLEEP is always y=1 and arms no scoreboard; pinned so the scheduler cannot fold the chain.
    return [_row(f"{g_p}NANOSLEEP " + hex(NANOSLEEP_REQ), pinned_ctrl(11))] * n


# Ring setup rows run before every user row, so they are pinned: a SCHED row there makes
# the scheduler re-derive nearby user waits, which the identity gate refuses. The stalls are the
# scheduler's own answer for these fixed-latency uniform ops (UIMAD.WIDE/UIMAD/USHF -> UIMAD*).
SETUP_SRC_STALL = 4      # S2R / S2UR / LDCU: hand the result to a barrier
SETUP_ALU_STALL = 4      # uniform ALU feeding another uniform ALU


def src_ctrl(sb: int) -> dict:
    return pinned_ctrl(SETUP_SRC_STALL, yld=0, wr=sb)


def use_ctrl(sb: int, stall: int = SETUP_ALU_STALL) -> dict:
    return pinned_ctrl(stall, yld=0, wait=1 << sb)


def alu_ctrl(stall: int = SETUP_ALU_STALL) -> dict:
    return pinned_ctrl(stall, yld=0)


def _setup_ctrl(pin_wr: Optional[int], *, wait: bool = False,
                stall: int = SETUP_ALU_STALL) -> Optional[dict]:
    """A setup row's control: SCHED (None), or pinned behind ``pin_wr``'s barrier."""
    if pin_wr is None:
        return None
    return use_ctrl(pin_wr, stall) if wait else alu_ctrl(stall)


def launch_dims(grid, block) -> tuple:
    gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
    bx, by, bz = (list(block) + [1, 1, 1])[:3]
    return gx, gy, gz, bx, by, bz, (bx * by * bz + 31) // 32


def linear_tid_ops(rt: int, t: int, one: int, block) -> list:
    """Rows that leave ``linear_tid >> 5`` in UR{t} for any block shape, as (kind, text)."""
    bx, by, bz = (tuple(int(v) for v in block) + (1, 1, 1))[:3]
    ops = [("s2r", f"S2R R{rt}, SR_TID.X"), ("r2ur", f"R2UR UR{t}, R{rt}")]
    if by * bz > 1:
        ops += [("s2r", f"S2R R{rt}, SR_TID.Y"),
                ("r2ur", f"R2UR UR{one}, R{rt}"),
                ("ualu", f"UIMAD UR{t}, UR{one}, {hex(bx)}, UR{t}")]
        if bz > 1:
            ops += [("s2r", f"S2R R{rt}, SR_TID.Z"),
                    ("r2ur", f"R2UR UR{one}, R{rt}"),
                    ("ualu", f"UIMAD UR{t}, UR{one}, {hex(bx * by)}, UR{t}")]
    ops.append(("ualu", f"USHF.R.U32.HI UR{t}, URZ, 0x5, UR{t}"))
    return ops


def _warp_index_rows(kit: EpilogueKit, arch, grid, block, g_p: str = "",
                     g_u: str = "", pin_wr: Optional[int] = None,
                     warp_in_cta: Optional[int] = None) -> list:
    """Leave the warp's global index in ``kit.ur_t``; with ``warp_in_cta``, the compact CTA
    index instead. SCHED, or pinned to ``pin_wr``."""
    gx, gy, gz, bx, by, bz, wpb = launch_dims(grid, block)
    rt, t, one = kit.r_tmp, kit.ur_t, kit.ur_one
    src = None if pin_wr is None else src_ctrl(pin_wr)  # one dict, shared by the reads
    ctrl = {"s2r": lambda: src,
            "r2ur": lambda: _setup_ctrl(pin_wr, wait=True, stall=ur_move_to_ualu_stall(arch)),
            "ualu": lambda: _setup_ctrl(pin_wr)}
    rows = [_row(f"{g_u if kind == 'ualu' else g_p}{text}", ctrl[kind]())
            for kind, text in linear_tid_ops(rt, t, one, (bx, by, bz))]
    if warp_in_cta is not None:
        # Nonselected warps run the kernel but cannot store or take a counter.
        rows += [_row(f"MOV R{rt}, UR{t}"),
                 _row(f"ISETP.EQ.U32.AND P{kit.p}, PT, R{rt}, "
                      f"{hex(warp_in_cta)}, P{kit.p}"),
                 _row(f"UMOV UR{t}, 0x0")]
        wpb = 1
    axes = [("X", wpb)] + ([("Y", gx * wpb)] if gy > 1 or gz > 1 else [])
    if gz > 1:
        axes.append(("Z", gx * gy * wpb))
    for axis, scale in axes:
        rows.append(_row(f"{g_u}S2UR UR{one}, SR_CTAID.{axis}", src))
        rows.append(_row(f"{g_u}UIMAD UR{t}, UR{one}, {hex(scale)}, UR{t}",
                         _setup_ctrl(pin_wr, wait=True)))
    return rows


def slot_math_rows(kit: EpilogueKit, plan: KtimePlan, grid: tuple,
                   block: tuple, param_slot: int, g_p: str = "",
                   g_u: str = "", word0: int = 0,
                   pin_wr: Optional[int] = None,
                   lead: int = BASE_LEAD) -> list[dict]:
    """Leave a store base in kit.ur_base:+1 and 1 in kit.ur_one (ring setup).

    base = buf + FILE_HEADER + slot * stride + 4 * word0 + lead. ``pin_wr`` pins every
    variable-latency source to that scoreboard: a SCHED source in the ring setup could take
    an index a later user row re-arms, gaining that row a wait (the identity gate refuses that).
    """
    b, t, one = kit.ur_base, kit.ur_t, kit.ur_one
    # Each UIMAD.WIDE's pair is read next by another wide op or the caller's first row, so it
    # keeps the 64-bit pair floor (model.UALU_WIDE_STALL), not the 32-bit setup stall.
    return _warp_index_rows(kit, plan.arch, grid, block, g_p, g_u, pin_wr) + [
        _row(f"{g_u}LDCU.64 UR{b}, c[0x0][{hex(param_slot)}]",
             None if pin_wr is None else src_ctrl(pin_wr)),
        _row(f"{g_u}UIMAD.WIDE.U32 UR{b}, UR{t}, {hex(plan.words_per_warp * 4)}, UR{b}",
             _setup_ctrl(pin_wr, wait=True, stall=UALU_WIDE_STALL)),
        _row(f"{g_u}UMOV UR{one}, 0x1", _setup_ctrl(pin_wr)),
        _row(f"{g_u}UIMAD.WIDE.U32 UR{b}, UR{one}, {hex(FILE_HEADER + 4 * word0 + lead)}, UR{b}",
             _setup_ctrl(pin_wr, stall=UALU_WIDE_STALL))]


def elect_rows(arch: Optional[str], pk: int, pair: int) -> list[dict]:
    """Elect the lowest active lane into Pk: ELECT where the arch has it, else
    VOTE.ANY / S2R SR_LTMASK / LOP3 / ISETP on the R pair ``pair`` (free here)."""
    if _spell.has_elect(arch):
        return [_row(f"ELECT P{pk}, URZ, PT")]
    rl, rm = pair, pair + 1
    return [_row(f"VOTE.ANY R{rm}, PT, PT"),
            _row(f"S2R R{rl}, SR_LTMASK"),
            _row(f"LOP3.LUT R{rl}, R{rm}, R{rl}, RZ, 0xc0, !PT"),
            _row(f"ISETP.EQ.U32.AND P{pk}, PT, R{rl}, RZ, PT")]


def _slot_broadcast_rows(kit: EpilogueKit, reg: int) -> list[dict]:
    """Counted mode: broadcast the elected lane's count to every lane (FLO + SHFL.IDX)."""
    rk = kit.r_rank
    return [_row(f"VOTE.ANY R{reg}, PT, P{kit.p}"),
            _row(f"FLO.U32 R{reg}, R{reg}"),
            _row(f"SHFL.IDX PT, R{rk}, R{rk}, R{reg}, 0x1f")]


def _ring_slot_rows(kit: EpilogueKit, wf) -> list[dict]:
    """Ring law: count c -> slot ``cap + ((c - cap) & (ring - 1))`` from the cap on.

    With d = c - cap and s = d >> 31 the slot is cap + (d & (mask | s)): no compare or
    select (IMNMX is SM-illegal on sm_100a). Holds for counts below 2^31.
    """
    rk, x, rt = kit.r_rank, kit.r_aux, kit.r_tmp
    cap, mask = int(wf.max_warps or 0), int(wf.ring_slots) - 1
    if not cap:
        return [_row(f"LOP3.LUT R{rt}, R{rk}, {hex(mask)}, RZ, 0xc0, !PT")]
    return [_row(f"IADD3 R{x}, PT, PT, R{rk}, -{hex(cap)}, RZ"),
            _row(f"SHF.R.S32.HI R{rt}, RZ, 0x1f, R{x}"),
            _row(f"LOP3.LUT R{rt}, R{x}, {hex(mask)}, R{rt}, 0xe0, !PT"),
            _row(f"IADD3 R{rt}, PT, PT, R{rt}, {hex(cap)}, RZ")]


def _need_counted_kit(kit: EpilogueKit, wf) -> None:
    if kit.r_rank is None or (wf.ring_slots and kit.r_aux is None):
        raise KtimeError(
            "ktime_no_budget",
            "counted mode needs the rank register and, with a late ring, "
            "a scratch beside it (EpilogueKit.r_rank / r_aux; driver "
            "_shard_kit)")


def _slot_r_ok(kit: EpilogueKit, plan: KtimePlan, block, spare_r) -> bool:
    wf = plan.warps
    if (kit.r_addr is None or wf.counted or wf.tail_ctas is not None or wf.ranges
            or wf.warp_in_cta is not None
            or slot0_offset(plan.table_words) != kit.address_bias):
        return False
    bx, by, bz = (tuple(int(v) for v in block) + (1, 1, 1))[:3]
    need = (1 if by * bz > 1 else 0) + (1 if bz > 1 else 0)
    return len(tuple(spare_r)) >= need


@dataclass(frozen=True)
class _SlotSetup:
    """An exit can defer its address only when the lane and vote have homes
    through the slot math. The store predicate guards the fallback until then."""
    lane: int
    vote: int
    lanes: int
    check: int
    ranked: bool
    desc_bank: Optional[int]


def _slot_rows_r(kit: EpilogueKit, plan: KtimePlan, grid, block, spare_r,
                 *, elect: bool, shadow=(),
                 meta3_r: Optional[int] = None,
                 warp_index: bool = True,
                 setup: Optional[_SlotSetup] = None,
                 post_interleave: Sequence[dict] = ()) -> list[dict]:
    """The R-side slot math: every variable-latency read first, then the global warp index
    in R and one IMAD.WIDE for the address. ``LEA.HI Rd, Ra, Rb, RZ, 0x1b`` is
    ``Rb + (Ra >> 5)``, ptxas's form.

    With a multi-lane setup, start the SM id read early and test the active
    lanes while the base address loads. The selected path computes the final
    address once, after the branch.
    """
    wf = plan.warps
    gx, gy, gz, bx, by, bz, wpb = launch_dims(grid, block)
    stride = plan.words_per_warp * 4
    rt, t, one = kit.r_tmp, kit.ur_t, kit.ur_one
    a, pk = kit.r_addr, kit.p
    spare = list(spare_r)
    ry = spare.pop(0) if by * bz > 1 else None
    rz = spare.pop(0) if bz > 1 else None
    # A 1-D grid reads the block index into a spare R: no S2UR <-> LDC spacing
    # (B300: 531 -> 518 cy on permute, 326 -> 306 on gelu2).
    rc = spare.pop(0) if gy == gz == 1 and spare else None
    rows: list[dict] = []
    ranked = setup is not None and setup.ranked
    if ranked:
        rows.append(_row(f"S2R R{setup.lane}, SR_LTMASK"))
    if setup is not None and meta3_r is not None:
        rows.append(_gather_row(f"S2R R{meta3_r - 3}, SR_VIRTUALSMID"))
    rows += [_row(f"S2R R{r}, SR_{sreg}") for r, sreg in
             ((rt, "TID.X"), (ry, "TID.Y"), (rz, "TID.Z"), (rc, "CTAID.X")) if r is not None]
    # The parameter load goes before the S2UR (the scheduler spaces an S2UR 8 cycles ahead
    # of an LDC, 1 behind). The pre-Hopper election uses the address pair: before its load.
    if elect and not _spell.has_elect(plan.arch):
        rows += elect_rows(plan.arch, pk, a)
    rows.append(_row(f"LDC.64 R{a}, c[0x0][{hex(plan.param_slot)}]"))
    if setup is not None and setup.desc_bank is not None:
        rows.append(_row(f"LDCU.64 UR{kit.ur_base}, c[0x0][{hex(setup.desc_bank)}]"))
    if rc is None:
        rows.append(_row(f"S2UR UR{one}, SR_CTAID.X"))
    if gy > 1 or gz > 1:
        rows.append(_row(f"S2UR UR{t}, SR_CTAID.Y"))
    if elect and _spell.has_elect(plan.arch) and not ranked:
        rows += elect_rows(plan.arch, pk, a)
    if setup is not None:
        r_vote, lane_r = setup.vote, setup.lane
        shadow_list = list(shadow)
        rows.append(_row(f"VOTE.ANY R{r_vote}, PT, PT"))
        # Interleave independent shadow rows between VOTE -> LOP3 -> ISETP to hide 4-cy RAWs.
        mid = max(2, len(shadow_list) // 2)
        rows += shadow_list[:mid]
        if ranked:
            rows.append(_row(f"LOP3.LUT R{lane_r}, R{r_vote}, R{lane_r}, RZ, 0xc0, !PT"))
            rows.append(_row(f"POPC R{r_vote}, R{r_vote}"))
            rows.append(_row(f"POPC R{lane_r}, R{lane_r}"))
        else:
            v_mask = (1 << setup.lanes) - 1
            rows.append(_row(f"LOP3.LUT R{r_vote}, R{r_vote}, {hex(v_mask)}, RZ, 0xc0, !PT"))
        rows += shadow_list[mid:]
    else:
        rows += shadow
    rows += mem_desc_rows(kit, plan.arch)
    if gy > 1 or gz > 1:
        rows.append(_row(f"UIMAD UR{one}, UR{t}, {hex(gx)}, UR{one}"))
        if gz > 1:
            rows.append(_row(f"S2UR UR{t}, SR_CTAID.Z"))
            rows.append(_row(f"UIMAD UR{one}, UR{t}, {hex(gx * gy)}, UR{one}"))
    if wpb != 1 and rc is None:
        rows.append(_row(f"UIMAD UR{one}, UR{one}, {hex(wpb)}, URZ"))
    if ranked:
        rows.append(_row(f"ISETP.LT.U32.AND P{setup.check}, PT, R{r_vote}, {hex(setup.lanes)}, PT"))
        rows.append(_row(f"ISETP.EQ.U32.AND P{pk}, PT, R{lane_r}, RZ, PT"))
    elif setup is not None:
        rows.append(_row(f"ISETP.NE.U32.AND P{setup.check}, PT, R{r_vote}, {hex(v_mask)}, PT"))
    rows += [_row(_spell.mad_imm(rt, r, scale, rt))
             for r, scale in ((ry, bx), (rz, bx * by)) if r is not None]
    if setup is not None and not ranked:
        # R{rt} holds exact linear_tid for every 1D/2D/3D block; lane_id == linear_tid & 0x1f.
        rows.append(_row(f"LOP3.LUT R{lane_r}, R{rt}, 0x1f, RZ, 0xc0, !PT"))
    post_done = False
    if rc is not None and wpb == 1:
        rows.append(_row(f"LEA.HI R{rt}, R{rt}, R{rc}, RZ, 0x1b"))
    elif rc is not None:
        rows.append(_row(f"SHF.R.U32.HI R{rt}, RZ, 0x5, R{rt}"))
        if len(post_interleave) == 2:
            rows.append(post_interleave[0])
            rows.append(_row(_spell.mad_imm(rt, rc, wpb, rt)))
            rows.append(post_interleave[1])
            post_done = True
        else:
            rows.append(_row(_spell.mad_imm(rt, rc, wpb, rt)))
    else:
        rows.append(_row(f"LEA.HI R{rt}, R{rt}, UR{one}, RZ, 0x1b"))
    lo = 0
    if wf.ctas is not None:
        lo, hi = wf.ctas
        if lo:
            rows.append(_row(f"IADD3 R{rt}, PT, PT, R{rt}, -{hex(lo * wpb)}, RZ"))
        rows.append(_row(f"ISETP.LT.U32.AND P{pk}, PT, R{rt}, "
                         f"{hex((hi - lo + 1) * wpb)}, P{pk}"))
    if setup is None:
        rows.append(_row(f"IMAD.WIDE.U32 R{a}, R{rt}, {hex(stride)}, R{a}"))
    if meta3_r is not None:
        g = _gather_row(f"IADD3 R{meta3_r}, PT, PT, R{rt}, {hex(lo * wpb)}, RZ"
                        if lo else gather_move(meta3_r, f"R{rt}", 1))
        rows.append(g)
    elif warp_index:
        rows.append(_row(f"R2UR UR{t}, R{rt}"))
        if lo:
            rows.append(_row(f"UIADD3 UR{t}, UPT, UPT, UR{t}, {hex(lo * wpb)}, URZ"))
    if not post_done:
        rows += post_interleave
    return rows


def block_slot_rows(kit: EpilogueKit, plan: KtimePlan, grid, block,
                    g_p: str = "",
                    slot_bcast_reg: Optional[int] = None, *,
                    elect: bool = False,
                    spare_r: Sequence[int] = (),
                    shadow: Sequence[dict] = (),
                    meta3_r: Optional[int] = None,
                    warp_index: bool = True,
                    setup: Optional[_SlotSetup] = None,
                    post_interleave: Sequence[dict] = ()) -> list[dict]:
    """The exit block's slot: the record address in R pair ``kit.r_addr``, the global
    warp index in ``kit.ur_t`` and the lane predicate ``kit.p`` narrowed by ``plan.warps``.

    The scheduler fills control words but never reorders rows, so the order here is the
    order that runs: every variable-latency read issues first. ``ctas`` keeps a range
    (unsigned compare, no atomic); ``max_warps`` hands out slots with one atomic per warp,
    grid-wide or per SM (``smids``); ``tail_ctas`` keeps a head and a tail range with
    ``slot = t + w*(C-B) - (C-B)``, ``w = (t - C) >> 31``. ``shadow`` rows of the caller
    issue in the reads' latency. ``warp_index`` False skips leaving the index in ``ur_t``.
    """
    if _slot_r_ok(kit, plan, block, spare_r):
        return _slot_rows_r(kit, plan, grid, block, spare_r, elect=elect,
                            shadow=shadow, meta3_r=meta3_r,
                            warp_index=warp_index,
                            setup=setup, post_interleave=post_interleave)
    wf = plan.warps
    gx, gy, gz, _bx, _by, _bz, wpb = launch_dims(grid, block)
    b, t, one, a = kit.ur_base, kit.ur_t, kit.ur_one, kit.r_addr
    slot0 = slot0_offset(plan.table_words)
    rows = _uniform_slot_head(kit, plan, grid, block, g_p, elect, shadow)
    # warp_in_cta keeps one compact slot per CTA.
    narrow, idx = _narrow_slot(kit, wf, 1 if wf.warp_in_cta is not None else wpb,
                               gx * gy * gz)
    rows += narrow
    if not wf.counted:
        rows.append(_row(f"UIMAD.WIDE.U32 UR{b}, UR{idx}, {hex(plan.words_per_warp * 4)}, UR{b}"))
    if kit.address_bias and wf.counted:
        raise KtimeError("ktime_sched_verify", "counted slots require an unbiased address")
    if slot0 != kit.address_bias:
        rows += [_row(f"UMOV UR{one}, 0x1"),
                 _row(f"UIMAD.WIDE.U32 UR{b}, UR{one}, {hex(slot0 - kit.address_bias)}, UR{b}")]
    if a is not None:
        rows += [_row(f"MOV R{a}, UR{b}"), _row(f"MOV R{a + 1}, UR{b + 1}")]
    rows += mem_desc_rows(kit, plan.arch)
    if wf.warp_in_cta is not None and warp_index:
        # Restore the global warp index for the metadata once the address is formed.
        rows += [_row(f"UMOV UR{one}, {hex(wf.warp_in_cta)}"),
                 _row(f"UIMAD UR{t}, UR{t}, {hex(wpb)}, UR{one}")]
    if wf.counted:
        return rows + _counted_slot_rows(kit, plan, slot0, slot_bcast_reg)
    if meta3_r is not None:
        rows.append(_gather_row(gather_move(meta3_r, f"UR{t}", 1)))
    if post_interleave:
        rows += list(post_interleave)
    return rows


def _uniform_slot_head(kit: EpilogueKit, plan: KtimePlan, grid, block, g_p: str, elect: bool,
                       shadow: Sequence[dict]) -> list[dict]:
    """The warp index rows with every read first (nothing they read is written by the
    derivation), then the parameter load, the election and the caller's shadow rows."""
    rows = _warp_index_rows(kit, plan.arch, grid, block, g_p, warp_in_cta=plan.warps.warp_in_cta)
    _gx, _gy, _gz, bx, by, bz, _wpb = launch_dims(grid, block)
    hoist = [i for i, r in enumerate(rows)
             if r["sass"] == f"S2UR UR{kit.ur_one}, SR_CTAID.X" and bx * by * bz == bx]
    first = next(i for i, r in enumerate(rows) if "SR_TID.X" in r["sass"])
    head = [rows[first]] + [rows[i] for i in hoist]
    rest = [r for i, r in enumerate(rows) if i != first and i not in hoist]
    return (head + [_row(f"LDCU.64 UR{kit.ur_base}, c[0x0][{hex(plan.param_slot)}]")]
            + (elect_rows(plan.arch, kit.p, kit.r_addr) if elect else []) + list(shadow) + rest)


def _narrow_slot(kit: EpilogueKit, wf, wpb: int, n_ctas: int) -> tuple:
    """(rows, UR holding the slot index): the warp filter's ranges narrow the lane predicate
    ``kit.p`` and turn the global warp index in ``kit.ur_t`` into a slot."""
    rt, t, one, pk = kit.r_tmp, kit.ur_t, kit.ur_one, kit.p
    rows: list[dict] = []
    idx = t
    two = wf.tail_ctas is not None
    if wf.ctas is not None and not two:
        lo, hi = wf.ctas
        if lo:
            idx = one
            rows.append(_row(f"UIADD3 UR{one}, UPT, UPT, UR{t}, -{hex(lo * wpb)}, URZ"))
        rows.append(_row(f"MOV R{rt}, UR{idx}"))
        rows.append(_row(f"ISETP.LT.U32.AND P{pk}, PT, R{rt}, {hex((hi - lo + 1) * wpb)}, P{pk}"))
    if wf.ranges:
        # The range chain leaves slot t - g_i in URone; out of range it wraps high.
        from .direct import _slot_chain, FILTER_UP
        segs = wf.segments(wpb)
        idx = one
        rows += [_row(x) for x in _slot_chain(f"UR{t}", f"UR{one}", segs, n_ctas * wpb,
                                              uniform=True, pred=f"UP{FILTER_UP}")[:-1]]
        rows.append(_row(f"UIADD3 UR{one}, UPT, UPT, UR{t}, -UR{one}, URZ"))
        rows.append(_row(f"MOV R{rt}, UR{one}"))
        rows.append(_row(f"ISETP.LT.U32.AND P{pk}, PT, R{rt}, "
                         f"{hex(sum(c for _f, c in segs))}, P{pk}"))
    if two:
        rows += _two_range_rows(kit, wf, wpb)
        idx = one
    return rows, idx


def _two_range_rows(kit: EpilogueKit, wf, wpb: int) -> list[dict]:
    """A head range from block 0 and a tail range after it: the slot is t - B in the head and
    t - C + (B's warps) in the tail."""
    rt, t, one, pk = kit.r_tmp, kit.ur_t, kit.ur_one, kit.p
    (lo, hi), (tlo, _thi) = wf.ctas, wf.tail_ctas
    head_w, tail_w = (hi + 1) * wpb, tlo * wpb
    gap = tail_w - head_w
    if lo or gap <= 0 or tail_w >= 1 << 31:
        raise KtimeError(
            "ktime_selection",
            f"the two-range slot math needs warps.ctas from block 0, "
            f"warps.tail_ctas after it, and a tail start under 2^31 "
            f"warps (got {list(wf.ctas)} and {list(wf.tail_ctas)})")
    return [_row(f"UIADD3 UR{one}, UPT, UPT, UR{t}, -{hex(head_w)}, URZ"),          # t - B
            _row(f"MOV R{rt}, UR{one}"),
            _row(f"ISETP.GE.U32.AND P{pk}, PT, R{rt}, {hex(gap)}, P{pk}"),           # in range
            _row(f"UIADD3 UR{one}, UPT, UPT, UR{one}, -{hex(gap)}, URZ"),            # t - C
            _row(f"USHF.R.U32.HI UR{one}, URZ, 0x1f, UR{one}"),
            _row(f"UIMAD UR{one}, UR{one}, {hex(gap)}, UR{t}"),
            _row(f"UIADD3 UR{one}, UPT, UPT, UR{one}, -{hex(gap)}, URZ")]            # the slot


def _counted_slot_rows(kit: EpilogueKit, plan: KtimePlan, slot0: int,
                       slot_bcast_reg: Optional[int]) -> list[dict]:
    """Counted mode: one atomic per warp hands out the slot, grid-wide or per SM."""
    wf = plan.warps
    _need_counted_kit(kit, wf)
    rt, one, a, pk, rk = kit.r_tmp, kit.ur_one, kit.r_addr, kit.p, kit.r_rank
    stride = plan.words_per_warp * 4

    def slot_rows(per: int) -> list[dict]:
        if wf.ring_slots:
            return _ring_slot_rows(kit, wf) + [
                _row(f"IMAD.WIDE.U32 R{a}, R{rt}, {hex(stride)}, R{a}")]
        return [_row(f"ISETP.LT.U32.AND P{pk}, PT, R{rk}, {hex(per)}, P{pk}"),
                _row(f"IMAD.WIDE.U32 R{a}, R{rk}, {hex(stride)}, R{a}")]

    def atomic(off: int) -> list[dict]:
        rows = [_row(f"MOV R{rt}, 0x1"), _slot_claim_row(kit, a, off)]
        if slot_bcast_reg is not None:
            rows += _slot_broadcast_rows(kit, slot_bcast_reg)
        return rows
    if wf.smids is None:
        return atomic(4 * HEADER_COUNT_WORD - slot0) + slot_rows(plan.warp_slots)
    lo, hi = wf.smids
    cap = int(wf.slots_per_domain)
    if plan.table_words * 4 < 4 * (hi - lo + 1):
        raise KtimeError(
            "ktime_sched_verify",
            f"table_words {plan.table_words} holds fewer counters than "
            f"the SM range [{lo}, {hi}] needs (driver bug)")
    rows = [_row(f"S2R R{rt}, SR_VIRTUALSMID")]
    if lo:
        rows.append(_row(f"ISETP.GE.U32.AND P{pk}, PT, R{rt}, {hex(lo)}, P{pk}"))
    rows.append(_row(f"ISETP.LE.U32.AND P{pk}, PT, R{rt}, {hex(hi)}, P{pk}"))
    # s = smid - lo stays in URone across the atomic; the address walks slot 0, + 4s,
    # + count * stride, + s * (cap * stride - 4).
    rows.append(_row(f"R2UR UR{one}, R{rt}"))
    if lo:
        rows.append(_row(f"UIADD3 UR{one}, UPT, UPT, UR{one}, -{hex(lo)}, URZ"))
        rows.append(_row(f"MOV R{rt}, UR{one}"))
    rows.append(_row(f"IMAD.WIDE.U32 R{a}, R{rt}, 0x4, R{a}"))
    rows += atomic(-4 * plan.table_words) + slot_rows(cap)
    rows.append(_row(f"MOV R{rt}, UR{one}"))
    rows.append(_row(f"IMAD.WIDE.U32 R{a}, R{rt}, {hex(cap * stride - 4)}, R{a}"))
    return rows


EXIT_BLOCK_LABEL = "ktime_exit_block"   # the block's first row
EXIT_YIELD_WORK_FIRST = "work-first"
EXIT_YIELD_FREE_WARP = "free-warp"
EXIT_YIELD_DEFAULT = EXIT_YIELD_FREE_WARP
EXIT_YIELD_MODES = (EXIT_YIELD_WORK_FIRST, EXIT_YIELD_FREE_WARP)
# Per-row attr: kernelbox sets the yield bit after the scheduler fills the stall.
EXIT_YIELD_ATTR = {EXIT_YIELD_WORK_FIRST: "YIELD0",
                   EXIT_YIELD_FREE_WARP: "YIELD1"}
# Under work-first one gather move in eight (one 256-bit group) yields, so a chain never
# holds the SM long.
GATHER_YIELD_EVERY = 8
YIELD_POINT_CTRL = pinned_ctrl(2, yld=0)
EXIT_STAMP_STALL = 6
# The exit-word UMOV between a site's UP writer and its BRA.U is pinned at 11 (yield 1),
# so the branch reads UP at least 12 cycles after the writer. On H100 tma_ring hung
# at 6 cycles and passed at 12. driver.exit_vote_guard refuses a floor table above 12.
EXIT_VOTE_SPACER_STALL = 11
EXIT_VOTE_SPACER_CTRL = pinned_ctrl(EXIT_VOTE_SPACER_STALL, yld=1)
# The counted site's VOTEU.ANY is pinned so the ULOP3 reading it issues 6 cycles on (the
# same shape). Its wait mask is the EXIT row's own: the vote reads the EXIT's guard.
EXIT_COUNT_VOTE_STALL = 6
EXIT_COUNT_VOTE_CTRL = pinned_ctrl(EXIT_COUNT_VOTE_STALL, yld=1)
# A site's copy in front of a BRA to its EXIT reads the EXIT's guard where no row did:
# a pinned NOP first gives any fixed-latency predicate write 16 cycles (a scoreboarded one is in
# the NOP's and the vote's wait masks, cfgfacts.site_wait_rows).
EXIT_COPY_SETTLE_CTRL = pinned_ctrl(15)
# THE UP SAVE: a guarded warp-uniform EXIT with no UP free around it and no P dead at it
# saves the whole uniform predicate bank in one dead UR before its vote and restores it on the
# path where the warp stays. It uses only the one pair of forms ptxas itself emits for that, around
# fence.proxy.alias (nvcc 13.4 and 13.5 on every arch below:
# analysis/cuda135_probes/results/listings-13.5.37/fences.txt): ``UP2UR.B3 URs, UPR, URs, 0xff``
# puts UP0..UP6 (and UPT) into byte 3 of URs, keeping its other bytes, and ``UR2UP UPR, URs.B3``
# writes them all back (schema variants UP2UR_1883 with B3, and UR2UP_1884, whose 0xff mask
# nvdisasm leaves unprinted). ptxas emits no other UR2UP form, so no single UP is saved alone.
UP_SAVE_ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
# A pinned NOP goes first, so the save issues at least 5 cycles after the kernel's last row above
# the site, whatever that row's stall. A move that reads a whole predicate bank loses a write that
# lands after it issues: on the B300 a fixed-latency UP or P writer 1-3 cycles ahead was lost and
# was clean from 4, an R2P or UR2UP writer from 5, and the scheduler floors an unmeasured writer
# at 5 (sass-isa/tools/stall/P2R_SEMANTICS.md, "Ordering on the B300"). The
# save is SCHED behind it, so a scoreboarded writer's wait lands on the save.
EXIT_UP_SETTLE_STALL = 5
EXIT_UP_SETTLE_CTRL = pinned_ctrl(EXIT_UP_SETTLE_STALL)
# The restore is pinned at 12 cycles, so the guarded EXIT behind it and every later reader of a UP
# issue at least 12 cycles after it writes the bank: the distance the vote spacer keeps for the
# BRA.U, above the scheduler's guard law for a UR2UP before a BRA.U (9) and the 5 a later
# bank read needs. A stall of 12 encodes only yield 0.
EXIT_UP_RESTORE_STALL = 12
EXIT_UP_RESTORE_CTRL = pinned_ctrl(EXIT_UP_RESTORE_STALL)
# Only a test sets it False, to build a site with no restore row: the negative build whose outputs
# the output gate must refuse. The build memo keys on it.
EXIT_UP_RESTORE = True


def up_save_text(ur: int) -> str:
    """THE UP SAVE's save row, as ptxas writes it and nvdisasm prints it."""
    return f"UP2UR.B3 UR{ur}, UPR, UR{ur}, 0xff"


def up_restore_text(ur: int) -> str:
    """THE UP SAVE's restore row, as ptxas writes it and nvdisasm prints it."""
    return f"UR2UP UPR, UR{ur}.B3"


# THE P SAVE: a counting site whose kit finds no UP that no row touches and no
# vector P dead at every site writes its completion test into a P the kernel keeps live, so it
# saves that P in one R dead at every site and restores it where the lanes stay. A P and an R are
# per lane, so the lanes of a split warp parked elsewhere keep theirs, which is why this form
# fits a counting site where THE UP SAVE does not. Each row is in an operand form ptxas emits for one
# predicate, cited by one listing row per arch (corpus_harvest/ptxsass_maps/<arch>/<stem>/
# <stem>.sass:<line>, nvcc's own listings):
#   sm_100a  gpumode_wave_100_days_cuda_Day_54_q_cuda_cu :369 `P2R R26, PR, RZ, 0x1` and :608
#            `ISETP.NE.AND P2, PT, R26, RZ, PT`, which reads that R26 back (both in init_rand);
#            gpumode_wave_100_days_of_cuda_day51_gemm_cu :273 `P2R R96, PR, RZ, 0x1` and :373
#            `ISETP.NE.AND P0, PT, R96, RZ, PT` save P0 and restore it
#   sm_103a  gpumode_wave_100_days_cuda_Day_54_q_cuda_cu :369 and :608, the same two rows
#   sm_120a  gpumode_wave_100_days_cuda_Day_54_q_cuda_cu :380 `P2R R30, PR, RZ, 0x1` and :629
#            `ISETP.NE.AND P2, PT, R30, RZ, PT`
#   sm_90a   gpumode_wave_100_days_of_cuda_day51_gemm_cu :653 `P2R R69, PR, RZ, 0x10` and :672
#            `ISETP.NE.AND P4, PT, R69, RZ, PT`, which save P4 and restore it
# P2R's mask names the one
# predicate, and ``RZ`` as its third source leaves every other bit of Rs zero.
P_SAVE_ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
# Only a test sets it False, to build counting sites with no restore row: the negative build whose
# outputs the output gate must refuse. The build memo keys on it.
EXIT_P_RESTORE = True


def p_save_text(r: int, p: int) -> str:
    """THE P SAVE's save row: P``p`` into bit ``p`` of R``r``, every other bit zero."""
    return f"P2R R{r}, PR, RZ, {hex(1 << p)}"


def p_restore_text(r: int, p: int) -> str:
    """THE P SAVE's restore row: P``p`` is set exactly where the save found it set."""
    return f"ISETP.NE.AND P{p}, PT, R{r}, RZ, PT"


# THE P SAVE's site in the order _counting_site_rows writes it, each row as a listing
# prints it with no control or comment. p_save_site reads rows by it, for the emitter, the gate
# and waits alike.
_P_SITE = (
    ("save", re.compile(r"P2R R(\d+), PR, RZ, 0x[0-9a-f]+")),
    ("vote", re.compile(r"VOTEU\.ANY UR(\d+), UPT, (!?P[0-6]|PT)")),
    ("count", re.compile(r"ULOP3\.LUT UR(\d+), UR(\d+), UR(\d+), URZ, 0x30, !UPT")),
    ("test", re.compile(r"ISETP\.EQ\.U32\.AND P([0-6]), PT, RZ, UR(\d+), PT")),
    ("word", re.compile(r"UMOV UR\d+, .+")),
    ("branch", re.compile(r"@P([0-6]) BRA .+")),
    ("restore", re.compile(r"ISETP\.NE\.AND P([0-6]), PT, R(\d+), RZ, PT")),
)
P_SITE_ROW = dict(_P_SITE)
# A vector predicate a row names (never one of UP0..UP6, PT or UPT).
P_NAMED = re.compile(r"\bP([0-6])\b")


@dataclass(frozen=True)
class PSaveSite:
    """A whole THE P SAVE site in a listing: the saved P, the save's R, the site's first and
    last rows, and the rows of its completion test and its branch."""
    k: int
    rs: int
    first: int
    last: int
    test: int
    branch: int


def p_save_site(text, n: int, save: int, restore: bool = True) -> Optional[PSaveSite]:
    """THE P SAVE's site around the P2R at row ``save`` of an ``n``-row listing whose
    row ``j`` is ``text(j)``, with no control or comment. It is one when its rows are exactly
    those _counting_site_rows writes: the save of Pk alone into Rs, our ballot and count of
    the remaining lanes, the completion test into Pk from that count, the exit-word UMOV, the
    branch on Pk and, with ``restore``, the restore of Pk from Rs, and when the ballot reads
    another P. None otherwise. What stands around the site is the caller's to check."""
    names = [name for name, _pat in _P_SITE if restore or name != "restore"]
    first = save - names.index("save")
    last = first + len(names) - 1
    if first < 0 or last >= n:
        return None
    got = {name: P_SITE_ROW[name].fullmatch(text(first + j)) for j, name in enumerate(names)}
    if any(m is None for m in got.values()):
        return None
    vote, count, test = got["vote"], got["count"], got["test"]
    k, rs = int(test.group(1)), int(got["save"].group(1))
    ok = (text(save) == p_save_text(rs, k) and int(got["branch"].group(1)) == k
          and count.group(1) == count.group(2) == test.group(2)
          and count.group(3) == vote.group(1) and vote.group(2).lstrip("!") != f"P{k}"
          and (not restore or text(last) == p_restore_text(rs, k)))
    return (PSaveSite(k, rs, first, last, first + names.index("test"),
                      first + names.index("branch")) if ok else None)


def _need_block_kit(kit: EpilogueKit) -> None:
    if kit.ur_exit is None or (kit.ur_clk is None and kit.r_exit_clock is None):
        raise KtimeError("ktime_no_budget",
                         "the exit block needs an exit word register and a UR or R for the exit stamp "
                         "(EpilogueKit.ur_exit and ur_clk or r_exit_clock)")
    if not kit.r_banks or kit.r_addr is None or kit.p is None:
        raise KtimeError(
            "ktime_no_budget",
            "the exit block needs at least one data bank, an even R pair "
            "for the slot address and a lane predicate (EpilogueKit."
            "r_banks / r_addr / p)")
    if kit.store_bits not in BANK_WORDS:
        raise KtimeError("ktime_no_budget",
                         f"store_bits {kit.store_bits} is not one of "
                         f"{sorted(BANK_WORDS)}")
    segs = BANK_WORDS[kit.store_bits] // SEG_REGS[kit.store_bits]
    if any(len(b) != segs for b in kit.r_banks):
        raise KtimeError("ktime_no_budget",
                         f"a {kit.store_bits}-bit bank has {segs} register "
                         f"segment(s), got {kit.r_banks}")
    if kit.store_bits == 256 and kit.desc_bank is None:
        raise KtimeError("ktime_no_budget",
                         "the 256-bit store form needs the memory descriptor "
                         "offset (EpilogueKit.desc_bank)")
    _need_up_save(kit)
    _need_p_save(kit)


def _need_up_save(kit: EpilogueKit) -> None:
    """THE UP SAVE's kit: a kit that saves the UPs votes into a UP of warp-uniform sites
    and names one UR for the bank, none of the block's or the entry's; a kit that does not names
    none. Anything else is a driver bug."""
    if not kit.up_saved:
        if kit.ur_save is not None:
            raise KtimeError("ktime_sched_verify",
                             f"the epilogue kit names UR{kit.ur_save} to save the uniform "
                             f"predicates but does not save them (driver bug)")
        return
    own = {kit.ur_base, kit.ur_base + 1, kit.ur_t, kit.ur_one, kit.ur_exit, kit.ur_clk,
           kit.ur_clk_entry}
    if kit.gt_entry is not None and kit.gt_entry.startswith("UR"):
        own.add(int(kit.gt_entry[2:]))
    if (kit.up is None or kit.vote_p or kit.ur_rem is not None or kit.ur_save is None
            or kit.ur_save in own):
        raise KtimeError("ktime_sched_verify",
                         f"the epilogue kit saves the uniform predicates around a guarded "
                         f"EXIT's vote, which needs the vote in a UP (up={kit.up}, "
                         f"vote_p={kit.vote_p}), warp-uniform sites (ur_rem={kit.ur_rem}) and "
                         f"a UR of its own (ur_save={kit.ur_save}, the block's and the entry's: "
                         f"{sorted(u for u in own if u is not None)}) (driver bug)")


def _need_p_save(kit: EpilogueKit) -> None:
    """THE P SAVE's kit: a kit that saves a P counts lanes (``ur_rem``), votes into a
    vector P (``vote_p``) other than the two-guard join's, saves no UP, and names one R for the
    save that is not the block's address pair or scratch, a kept temporary or the entry timer's;
    a kit that does not names no R. Anything else is a driver bug."""
    if not kit.p_saved:
        if kit.r_save is not None:
            raise KtimeError("ktime_sched_verify",
                             f"the epilogue kit names R{kit.r_save} to save a predicate around "
                             f"the counting sites but does not save one (driver bug)")
        return
    own = {kit.r_tmp, *kit.r_keep}
    if kit.r_exit_clock is not None:
        own.add(kit.r_exit_clock)
    if kit.r_addr is not None:
        own |= {kit.r_addr, kit.r_addr + 1}
    if kit.gt_entry is not None and kit.gt_entry.startswith("R"):
        own.add(int(kit.gt_entry[1:]))
    joins = sorted({p for _row, p in kit.p_join})
    if (kit.up is None or not kit.vote_p or kit.up in joins or kit.ur_rem is None
            or kit.up_saved or kit.r_save is None or kit.r_save in own):
        raise KtimeError("ktime_sched_verify",
                         f"the epilogue kit saves a predicate around the counting sites' "
                         f"completion test, which needs counting sites (ur_rem={kit.ur_rem}), "
                         f"the test in a vector P other than the join's (up={kit.up}, "
                         f"vote_p={kit.vote_p}, joins={joins}), no save of the UPs "
                         f"(up_saved={kit.up_saved}) and an R of its own (r_save={kit.r_save}, "
                         f"the block's, kept and entry Rs: {sorted(own)}) (driver bug)")


# Words one store of each width writes, and the registers one bank segment spans.
BANK_WORDS = {256: 8, 128: 4, 64: 2, 32: 1}
# In-place window tiers: (registers per store, base register alignment, first word
# alignment): 8 = STG.E.ENL2.256 from two quads, 4 = STG.E.128, 2 = STG.E.64, 1 = STG.E.
WINDOW_TIERS = ((8, 4, 8), (4, 4, 4), (2, 2, 2), (1, 1, 1))
SEG_REGS = {256: 4, 128: 4, 64: 2, 32: 1}
# Slots are 32-byte aligned for the 256-bit store (FILE_HEADER is 32 for the same reason).
SLOT_ALIGN_WORDS = 8
# Up to this many EXITs, the exit stamp goes out early as one predicated store per EXIT word.
EXIT_WORDS_BY_PREDICATE = 4
# Rotation key for a register a kernel store still reads: after unread banks, before read ones.
HELD_USER_READ = -0.5
# The fragment gather: an R home is stored in place only from a window filling an aligned
# 128-bit store (or two joined into 256); every other home is gathered into a rotating bank.
# Under the exit storm a store costs more than the R2UR a home saves (permute on B300:
# 20 stores in place vs 16 gathered). A test sets it False to build the old shape, every R
# home in place (the build memo keys on it).
GATHER_FRAGMENTS = True
FAST_EXIT_4LANE = True
FAST_EXIT_8LANE = True
# sm_120a sass_sched applies a 20-cycle conservative floor to unlearned MOV.64 -> STG.256;
# keeping >= 16 instructions between the last MOV.64 and STG.256 hides it with zero NOPs.
MOV64_STG256_TAIL = 16
INPLACE_MIN_WORDS = 4
WIDE_256_ARCHES = ("sm_100a", "sm_103a", "sm_120a")
SLOT_SLOW_LABEL = "ktime_slot_slow"
SLOT_DONE_LABEL = "ktime_slot_done"


def r_windows(regs: list[int]) -> list[list[int]]:
    """Sorted R homes as in-place windows: runs of consecutive registers cut at the widest
    aligned tier, widest windows first."""
    runs: list[list[int]] = []
    for r in regs:
        if runs and runs[-1][-1] == r - 1:
            runs[-1].append(r)
        else:
            runs.append([r])
    windows: list[list[int]] = []
    for run in runs:
        i = 0
        while i < len(run):
            n = next(n for n, reg_align, _w in WINDOW_TIERS
                     if len(run) - i >= n and run[i] % reg_align == 0)
            windows.append(run[i:i + n])
            i += n
    windows.sort(key=lambda w: (-len(w), w[0]))
    return windows


def fragment_regs(home_regs) -> frozenset:
    """R homes the block gathers: those whose 4-aligned quad is not all R homes."""
    homes = set(home_regs)
    if not GATHER_FRAGMENTS:
        return frozenset()
    return frozenset(u for u in homes
                     if not all(u - u % 4 + k in homes for k in range(4)))


# A whole 8-register window goes out as two 128-bit stores unless 256-bit joins are asked
# for: on B300 one in-place 256-bit store cost 4152 cy vs 3975 as two 128-bit stores.
def allow_256(kit: "EpilogueKit") -> bool:
    """May an in-place window of 8 go out as one 256-bit store?"""
    return kit.desc_bank is not None and (not GATHER_FRAGMENTS or bool(kit.join_banks))


def _split_inplace(src: dict, inplace: dict, allow_256: bool) -> tuple:
    """-> (in-place runs of 4 or 8 words, {word: reg} of the homes gathered instead)."""
    runs = _inplace_runs(inplace, allow_256)
    if not GATHER_FRAGMENTS:
        return runs, {}
    keep = [(w, r, n) for w, r, n in runs if n >= INPLACE_MIN_WORDS]
    frag = {w + k: r + k for w, r, n in runs if n < INPLACE_MIN_WORDS for k in range(n)}
    for w, r in frag.items():
        del inplace[w]
        src[w] = f"R{r}"
    return keep, frag


def _bank_frags(kit: "EpilogueKit", frag: dict) -> dict:
    """{bank: words}: gathered homes in a bank. The bank takes a group only after they are
    gathered, or a gather would overwrite a stamp the block has not read."""
    seg = SEG_REGS[kit.store_bits]
    out: dict = {}
    for w, r in frag.items():
        for bank in kit.r_banks:
            if any(q <= r < q + seg for q in bank):
                out.setdefault(bank, set()).add(w)
    return out


def _inplace_runs(inplace: dict, allow_256: bool) -> list:
    """{word: reg} -> [(word, reg, words)]: consecutive runs cut at the widest legal tier."""
    out = []
    words = sorted(inplace)
    i = 0
    while i < len(words):
        w, r = words[i], inplace[words[i]]
        n = 1
        while (i + n < len(words) and words[i + n] == w + n
               and inplace[words[i + n]] == r + n):
            n += 1
        k = 0
        while k < n:
            for size, reg_align, word_align in WINDOW_TIERS:
                if size == 8 and not allow_256:
                    continue
                if (n - k >= size and (r + k) % reg_align == 0
                        and (w + k) % word_align == 0):
                    out.append((w + k, r + k, size))
                    k += size
                    break
        i += n
    return out


def _store_row(kit: EpilogueKit, bits: int, word: int, reg: int,
               hi: Optional[int] = None, *, pred: Optional[int] = None,
               addr: Optional[int] = None) -> dict:
    """One store of ``bits`` at slot word ``word``. 256 bits take two quads, ``reg`` and
    ``hi``, not necessarily adjacent (spelling the second as reg + 4 faulted on B200)."""
    a = kit.r_addr if addr is None else addr
    pk = kit.p if pred is None else pred
    off = 4 * word + kit.address_bias
    if bits == 256:
        if hi is None:
            raise ValueError("a 256-bit store names both quads")
        if off % 0x20:
            raise KtimeError("ktime_sched_verify",
                             f"256-bit store offset {hex(off)} is not 32-byte aligned "
                             "(emitter bug)")
        addr_s = f"desc[UR{kit.ur_base}][R{a}.64{_imm(off) if off else ''}]"
        cache = {"evict-first": "EF.EFL2", "evict-last": "ELL2"}.get(kit.store_cache, "ENL2")
        return _row(f"@P{pk} STG.E.{cache}.256 {addr_s}, R{reg}, R{hi}")
    op = _stg(kit, {128: ".128", 64: ".64", 32: ""}[bits])
    asm_addr, dis_addr = _st_addr(kit, a, off)
    return _row(f"@P{pk} {op} {asm_addr}, R{reg}", ledger=f"@P{pk} {op} {dis_addr}, R{reg}")


def _tail_bank_pair(kit: EpilogueKit, *, avoid_quads: Sequence[int] = (),
                    entry_timer_reg: Optional[str] = None) -> Optional[int]:
    """An aligned even register pair ``(p, p+1)`` borrowed from dead ``kit.r_banks`` at tail,
    preferring quads not in ``avoid_quads`` and never colliding with ``entry_timer_reg``."""
    if kit.store_bits < 64 or not kit.r_banks:
        return None
    avoid = set(avoid_quads)
    quads = [q for bk in kit.r_banks for q in bk]
    ordered = [q for q in quads if q not in avoid] + [q for q in quads if q in avoid]
    seg = SEG_REGS[kit.store_bits]
    offsets = (0, 2) if seg >= 4 else (0,)
    for q in ordered:
        for off in offsets:
            p = q + off
            if p % 2 == 0 and (entry_timer_reg is None
                               or (f"R{p}" != entry_timer_reg
                                   and f"R{p + 1}" != entry_timer_reg)):
                return p
    return None


def _stamp_pair_rows(kit: EpilogueKit, rt: int, ur: int, clock_word: int,
                     timer_word: Optional[int], *,
                     arch: Optional[str] = None,
                     delay_timer_r: bool = False,
                     entry_timer_reg: Optional[str] = None,
                     pair_override: Optional[int] = None) -> list:
    """A clock stamp and its timer: both reads back to back, then the stores (no store may
    sit between the reads). On ``UR_BASE_STG_ARCHES``, when the timer lands in a register
    distinct from ``rt`` (and not ``entry_timer_reg``), both reads are direct ``CS2R.32``
    instructions back to back, saving the ``MOV R, UR`` and scoreboard wait. Otherwise the
    timer goes through ``ur`` (``kit.ur_one``, free at both pairs)."""
    s = pair_override if pair_override is not None else kit.r_stamp
    if timer_word is None:
        return [_row(f"CS2R.32 R{rt}, SR_CLOCKLO"), _store_row(kit, 32, int(clock_word), rt)]
    # Stamp pair: clock low half, timer high half, one 64-bit store.
    tmr_pair_ok = (pair_override is not None) or (s is not None and kit.r_timer == s + 1)
    paired = (s is not None and tmr_pair_ok and int(timer_word) == int(clock_word) + 1
              and (int(clock_word) + kit.address_bias // 4) % 2 == 0)
    tmr_r = (s + 1) if paired else kit.r_timer
    direct_timer_r = (arch in UR_BASE_STG_ARCHES and not delay_timer_r
                      and (paired or (tmr_r is not None and tmr_r != rt))
                      and (entry_timer_reg is None or f"R{tmr_r}" != entry_timer_reg))
    if direct_timer_r:
        clk_r = s if paired else rt
        tmr_r = s + 1 if paired else kit.r_timer
        reads = [_row(f"CS2R.32 R{clk_r}, SR_CLOCKLO"),
                 _row(f"CS2R.32 R{tmr_r}, {GLOBALTIMER_SR}")]
        if paired:
            return reads + [_store_row(kit, 64, int(clock_word), s)]
        return reads + [_store_row(kit, 32, int(clock_word), clk_r),
                        _store_row(kit, 32, int(timer_word), tmr_r)]
    clock = _row(f"CS2R.32 R{s if paired else rt}, SR_CLOCKLO")
    timer = _row(f"S2UR UR{ur}, {GLOBALTIMER_SR}")
    reads = [clock, timer]
    if paired:
        return reads + [_row(f"MOV R{s + 1}, UR{ur}"), _store_row(kit, 64, int(clock_word), s)]
    timer_r = kit.r_timer if kit.r_timer is not None else rt
    return reads + [_store_row(kit, 32, int(clock_word), rt),
                    _row(f"MOV R{timer_r}, UR{ur}"),
                    _store_row(kit, 32, int(timer_word), timer_r)]


def _gather_row(text: str) -> dict:
    r = _row(text)
    r["gather"] = True
    return r


def gather_move(dst: int, src: str, k: int) -> str:
    """The k-th gather move: MOV (ALU pipe) on even k, the FMA-pipe form on odd k, so the
    chain issues every cycle. IMAD.MOV.U32 has no UR spelling, so a UR source takes
    ``IMAD.U32 Rd, RZ, RZ, URx``. Constant bank sources take ``LDC Rd, c[0x0][off]``."""
    if src.startswith("c["):
        return f"LDC R{dst}, {src}"
    if k % 2 == 0:
        return f"MOV R{dst}, {src}"
    if src.startswith("UR"):
        return f"IMAD.U32 R{dst}, RZ, RZ, {src}"
    return f"IMAD.MOV.U32 R{dst}, RZ, RZ, {src}"


def _slot_sources(shard_points, extra_words) -> tuple:
    """(src, inplace): {word: "URk"} gathered, {word: R index} stored in place."""
    src: dict[int, str] = {}
    inplace: dict[int, int] = {}
    for pp in shard_points:
        # Only the stamps this point owns; a shared producer stamp is stored once.
        for home in point_homes(pp):
            for reg, slot in zip(home.regs_final(), home.slots):
                w = META_WORDS + slot
                if reg[:1] == "R" and reg[1:].isdigit():
                    inplace[w] = int(reg[1:])
                else:
                    src[w] = reg
    for slot, reg in extra_words:
        src[META_WORDS + int(slot)] = str(reg)
    return src, inplace


def _captured_words(shard_points) -> list[int]:
    """The record words direct capture stored while the kernel ran. They are not the exit
    block's to write, not even with the zero a wide store puts in a word nobody owns."""
    return [META_WORDS + int(slot) for pp in shard_points for home in point_homes(pp, shared=True)
            if home.storage == STORAGE_STORE for slot in home.slots]


def _bank_release(kit: EpilogueKit, runs) -> dict:
    """Rotation start key per bank: -1 unread, HELD_USER_READ, else the last in-place store
    reading it."""
    seg = SEG_REGS[kit.store_bits]
    last_read = {u: HELD_USER_READ for u in kit.r_held_user}
    for i, (_w, r, size) in enumerate(runs):
        last_read.update((u, i) for u in range(r, r + size))
    return {bank: max((last_read.get(u, -1) for q in bank
                       for u in range(q, q + seg)), default=-1)
            for bank in kit.r_banks}


def meta_bank(kit: EpilogueKit, shard_points, extra_words=()) -> Optional[tuple]:
    """The bank the meta words go to when nothing reads it at block start, else None; the
    block then gathers them during the slot math."""
    if kit.store_bits < 128 or not kit.r_banks:
        return None
    src, inplace = _slot_sources(shard_points, extra_words)
    runs, frag = _split_inplace(src, inplace, allow_256(kit))
    g = _Gather(kit, src, done=set(), runs=runs, frag=frag, meta_pre=None,
                exit_yield=EXIT_YIELD_DEFAULT)
    first = g.lru()
    return first[0] if first and g.release[first[0]] == -1 else None


_UR_NUM = re.compile(r"^UR(\d+)$")
_R_NUM = re.compile(r"^R(\d+)$")


def _mov64_source(v0: str, v1: str) -> Optional[str]:
    """Return the even-aligned 64-bit source operand for ``MOV.64`` (sm_120a), or None."""
    if v0 == "RZ" and v1 == "RZ":
        return "RZ"
    if v0 == "URZ" and v1 == "URZ":
        return "URZ"
    m0, m1 = _UR_NUM.fullmatch(v0), _UR_NUM.fullmatch(v1)
    if m0 and m1:
        u0, u1 = int(m0.group(1)), int(m1.group(1))
        if u0 % 2 == 0 and u1 == u0 + 1:
            return f"UR{u0}"
    m0, m1 = _R_NUM.fullmatch(v0), _R_NUM.fullmatch(v1)
    if m0 and m1:
        r0, r1 = int(m0.group(1)), int(m1.group(1))
        if r0 % 2 == 0 and r1 == r0 + 1:
            return f"R{r0}"
    return None


def _single_lane_slot_rows(kit: EpilogueKit, plan: KtimePlan,
                           src: dict, inplace: dict, *,
                           skip_words: Sequence[int] = (),
                           exit_yield: str = EXIT_YIELD_DEFAULT,
                           meta_pre: Optional[tuple] = None,
                           early_words: Sequence[int] = ()) -> list[dict]:
    """The 1-lane warp slot store path (also used as the fallback when lanes 0..3 are not all
    active)."""
    # Phase 1: whole windows in place, widest first; the rest are gathered.
    runs, frag = _split_inplace(src, inplace, allow_256(kit))
    rows = [_store_row(kit, 32 * size, w, r, r + 4 if size == 8 else None)
            for w, r, size in runs]
    g = _Gather(kit, src, done=set(int(w) for w in skip_words) | set(inplace), runs=runs,
                frag=frag, meta_pre=meta_pre, exit_yield=exit_yield, arch=plan.arch)
    if meta_pre is not None and g.lru()[:1] != [meta_pre]:
        raise KtimeError("ktime_sched_verify",
                         f"the record's first words were gathered into "
                         f"{meta_pre}, not the bank the rotation starts "
                         f"with ({g.lru()[:1]}) (emitter bug)")
    todo = [k for k in range(-(-plan.words_per_warp // g.per)) if g.units(k)]
    hole_bank = g.hole_banks() if g.per == 4 and g.seg == 4 and frag else {}
    # The meta group first when its bank is ready, then the early words, then the hole fills.
    first = {0} if meta_pre is not None and todo[:1] == [0] else set()
    early = {k for k in todo if k not in first and any(int(w) // g.per == k for w in early_words)}
    todo.sort(key=lambda k: (k not in first, k not in early, k not in hole_bank))
    i = 0
    while i < len(todo):
        k = todo[i]
        if k in hole_bank:
            g.emit(k, hole_bank[k])
            i += 1
            continue
        if i + 1 < len(todo) and todo[i + 1] == k + 1 and g.can_join(k):
            g.emit_joined(k)
            i += 2
            continue
        ready = g.lru()
        if not ready:
            raise KtimeError(
                "ktime_sched_verify",
                f"no bank is free of an R home not yet gathered for group "
                f"{k} (banks {list(kit.r_banks)}; the driver keeps one bank free "
                f"of them: _shard_kit, emitter bug)")
        g.emit(k, ready[0])
        i += 1
    return rows + g.rows


def _fast4_decompose(ws: list[int], skip: set[int], limit: int,
                     has_val) -> list[tuple[int, int]]:
    """Decompose a lane sub-chunk into aligned non-skip sub-units ``(w0, n)`` with ``n in (4,2,1)``."""
    out: list[tuple[int, int]] = []
    k = 0
    while k < len(ws):
        if k % 4 == 0 and k + 4 <= len(ws):
            quad = ws[k:k + 4]
            if (not any(w in skip or w >= limit for w in quad)
                    and sum(1 for w in quad if has_val(w)) >= 3):
                out.append((quad[0], 4))
                k += 4
                continue
        if ws[k] % 2 == 0 and k + 1 < len(ws) and has_val(ws[k]) and has_val(ws[k + 1]):
            out.append((ws[k], 2))
            k += 2
            continue
        if has_val(ws[k]):
            out.append((ws[k], 1))
        k += 1
    return out


def _can_fast_multi(kit: EpilogueKit, plan: KtimePlan,
                    shard_points: Sequence[PlannedPoint], *,
                    preserve_addr: bool = False) -> bool:
    """Whether this shard's exit block is eligible for the 4/8-lane active fast path.

    There each lane stores its own copy of an R home, so every lane must have written it. A
    stamp inside a divergent region, the point's own or its producer's, was not."""
    has_lane_varying_r = any(
        any(getattr(getattr(pp, "point", None), flag, False)
            for flag in ("lane_varying", "partial_stamp"))
        and any(h.storage == STORAGE_R for h in point_homes(pp))
        for pp in shard_points)
    return (
        FAST_EXIT_4LANE
        and GATHER_FRAGMENTS
        and _spell.has_bra_u_any(plan.arch)
        and len(kit.p_lanes) >= 5
        and kit.p_lanes[0] == kit.p
        and not plan.warps.counted
        and kit.r_addr is not None
        and kit.r_tmp is not None
        and kit.store_bits in (128, 256)
        and (not preserve_addr or len(kit.r_spare) >= 4)
        and not has_lane_varying_r
    )


@dataclass
class _FastMultiPlan:
    """Planned 4-lane or 8-lane fast exit layout before emission."""
    n_lanes: int
    mode_bits: int
    W: int
    G: int
    lane_bytes: int
    planned_wide: list
    batches: list
    planned_narrow: list
    meta_in_chunk0: bool
    early_meta_store: bool
    meta_q: Optional[int]
    inline_tail_lane: Optional[int]
    q_tail: Optional[int]
    n_slot_stores: int
    multi_lane_stores: int
    all_src: dict
    r_of_word: dict


def _is_contiguous_lanes(lanes: list[int]) -> bool:
    return bool(lanes) and lanes == list(range(lanes[0], lanes[-1] + 1))


def _plan_fast_multi(kit: EpilogueKit, plan: KtimePlan, src: dict, inplace: dict, *,
                     n_lanes: int, mode_bits: int, skip_words: Sequence[int],
                     meta_pre: Optional[tuple],
                     inline_tail_words: Sequence[int] = (),
                     entry_timer_reg: Optional[str] = None) -> Optional[_FastMultiPlan]:
    """Plan a 4-lane or 8-lane coalesced fast exit layout at ``mode_bits`` (256 or 128)."""
    quads = [q for bk in kit.r_banks for q in bk]
    if n_lanes == 8:
        if not FAST_EXIT_8LANE or len(kit.p_lanes) < 6:
            return None
    elif len(kit.p_lanes) < 5:
        return None
    if mode_bits == 256:
        # desc_bank is cleared for store_width=128. On sm_103a the
        # descriptor for ordinary stores (mem_desc) is still necessary.
        if plan.arch not in WIDE_256_ARCHES or kit.desc_bank is None or len(quads) < 2:
            return None
        W = 8
    else:
        if not quads:
            return None
        W = 4
    G = n_lanes * W
    lane_bytes = 4 * W

    all_src: dict[int, str] = {**src, **{w: f"R{r}" for w, r in inplace.items()}}
    r_of_word: dict[int, int] = dict(inplace)
    tail_set = {int(w) for w in inline_tail_words}
    skip = {int(w) for w in skip_words} - tail_set
    limit = plan.words_per_warp

    def has_val(w: int) -> bool:
        return w < limit and w not in skip and (w < META_WORDS or w in all_src)

    wide_chunks: list[dict] = []
    narrow_units: list[tuple[int, int]] = []
    n_chunks = -(-limit // G)
    for c in range(n_chunks):
        active_lanes: list[int] = []
        for l in range(n_lanes):
            ws = list(range(c * G + l * W, c * G + (l + 1) * W))
            if ws[0] >= limit or not any(has_val(w) for w in ws):
                continue
            if any(w in skip or w >= limit for w in ws):
                narrow_units.extend(_fast4_decompose(ws, skip, limit, has_val))
            else:
                active_lanes.append(l)
        if len(active_lanes) == 1:
            l = active_lanes[0]
            ws = list(range(c * G + l * W, c * G + (l + 1) * W))
            vals = [w for w in ws if has_val(w)]
            if 2 * len(vals) <= W:
                narrow_units.extend(_fast4_decompose(ws, skip, limit, has_val))
            else:
                wide_chunks.append({"c": c, "lanes": [l]})
        elif len(active_lanes) >= 2:
            if (n_lanes == 8 and not _is_contiguous_lanes(active_lanes)
                    and any(l >= 4 for l in active_lanes)):
                # Non-contiguous subsets spanning Wave B cannot use 1-2 ISETPs cleanly; let 4-lane handle.
                return None
            wide_chunks.append({"c": c, "lanes": active_lanes})

    multi_lane_stores = sum(1 for ch in wide_chunks if len(ch["lanes"]) >= 2)
    if multi_lane_stores == 0:
        return None
    # No reason to pay the stricter 0xff active-lane check if no chunk actually uses lanes 4..7.
    if n_lanes == 8 and not any(l >= 4 for ch in wide_chunks for l in ch["lanes"]):
        return None

    # Determine which lane owns inline_tail_words (if any) to guarantee same-lane WAW coherence.
    inline_tail_lane: Optional[int] = None
    if tail_set:
        tail_lanes: set[int] = set()
        for w in tail_set:
            covered = False
            for ch in wide_chunks:
                c = ch["c"]
                if c * G <= w < (c + 1) * G:
                    l = (w - c * G) // W
                    if l in ch["lanes"]:
                        tail_lanes.add(l)
                        covered = True
                        break
            if not covered:
                tail_lanes.add(0)
        if len(tail_lanes) != 1:
            return None
        inline_tail_lane = next(iter(tail_lanes))

    # Index live homes by the four-register bank which would overwrite
    # them. A half can keep a home in place only at the same word offset.
    # Banks are aligned, so a home belongs to at most one.
    homes = {q: {} for q in quads}
    for word, reg in r_of_word.items():
        q = reg & ~3
        if q in homes and has_val(word):
            homes[q][word] = reg - q

    def retire(start, n):
        if r_of_word:
            for w in range(start, start + n):
                r = r_of_word.get(w)
                if r is not None and (r & ~3) in homes:
                    homes[r & ~3].pop(w, None)

    q_release = {q: (HELD_USER_READ if any(r in kit.r_held_user for r in range(q, q + 4))
                     else -1.0) for q in quads}
    q_rank = {q: i for i, q in enumerate(quads)}

    def pick_bank(ch: dict, *, force_q0: Optional[int] = None,
                  held_meta_q: Optional[int] = None) -> Optional[tuple]:
        def candidates(half, pool):
            bases = {ch["c"] * G + lane * W + half * 4 for lane in ch["lanes"]}
            valid = (q for q in pool if q != held_meta_q
                     and (not homes[q] or all(w - off in bases for w, off in homes[q].items())))
            # With the opposite half fixed, only its one bank can be
            # excluded. No third choice can improve the pair's score.
            return sorted(valid, key=lambda q: (q_release[q], -len(homes[q]), q_rank[q]))[:2]

        low = candidates(0, (force_q0,) if force_q0 is not None else quads)
        if not low or mode_bits == 128:
            return (low[0],) if low else None
        high = candidates(1, quads)
        pairs = ((a, b) for a in low for b in high if a != b)
        return min(pairs, key=lambda p: (
            max(q_release[p[0]], q_release[p[1]]),
            q_release[p[0]] + q_release[p[1]],
            -len(homes[p[0]]) - len(homes[p[1]]),
            q_rank[p[0]], q_rank[p[1]],
        ), default=None)

    meta_q = meta_pre[0] if meta_pre is not None else None
    chunk0 = next((ch for ch in wide_chunks if ch["c"] == 0), None)
    meta_in_chunk0 = False
    early_meta_store = False
    store_idx = 0
    if meta_q is not None:
        if (chunk0 is not None and 0 in chunk0["lanes"] and meta_q in quads
                and pick_bank(chunk0, force_q0=meta_q) is not None):
            meta_in_chunk0 = True
        elif (0, 4) in narrow_units:
            early_meta_store = True
            narrow_units.remove((0, 4))
            q_release[meta_q] = float(store_idx)
            store_idx += 1
        else:
            # The warp index was written only to this bank. Another layout
            # must use it because ur_t may still hold a grid coordinate.
            return None

    pending = sorted(wide_chunks, key=lambda ch: (
        0 if (meta_in_chunk0 and ch is chunk0) else 1,
        0 if len(ch["lanes"]) == n_lanes else (1 if len(ch["lanes"]) >= 2 else 2),
        ch["c"],
    ))
    meta_pending = meta_in_chunk0
    planned_wide: list[tuple[dict, tuple]] = []
    while pending:
        picked = None
        for ch in pending:
            fq0 = meta_q if (meta_pending and ch is chunk0) else None
            hmq = meta_q if (meta_pending and ch is not chunk0) else None
            bk = pick_bank(ch, force_q0=fq0, held_meta_q=hmq)
            if bk is not None:
                picked = (ch, bk)
                break
        if picked is None:
            return None
        ch, bk = picked
        planned_wide.append((ch, bk))
        pending.remove(ch)
        for lane in ch["lanes"]:
            retire(ch["c"] * G + lane * W, W)
        for q in bk:
            q_release[q] = float(store_idx)
        store_idx += 1
        if ch is chunk0:
            meta_pending = False

    planned_narrow: list[tuple[int, int, int]] = []
    for w0, n in narrow_units:
        def q_safe(q: int) -> bool:
            return all(w == w0 + off and off < n for w, off in homes[q].items())

        q = min(filter(q_safe, quads), key=lambda q: (q_release[q], q_rank[q]), default=None)
        if q is None:
            return None
        planned_narrow.append((w0, n, q))
        retire(w0, n)
        q_release[q] = float(store_idx)
        store_idx += 1

    # Partition planned_wide into maximal consecutive disjoint-bank batches so Wave A/B
    # predicate switches are shared and adjacent chunks interleave to hide store latencies.
    batches: list[list[tuple[dict, tuple]]] = []
    for ch, bk in planned_wide:
        if batches:
            used_q = {q for _c, b in batches[-1] for q in b}
            if not (used_q & set(bk)):
                batches[-1].append((ch, bk))
                continue
        batches.append([(ch, bk)])

    q_tail: Optional[int] = None
    if inline_tail_lane is not None and inline_tail_lane != 0:
        avoid = list(planned_wide[-1][1]) if planned_wide else []
        if planned_narrow:
            avoid.append(planned_narrow[-1][2])
        q_tail = _tail_bank_pair(kit, avoid_quads=avoid, entry_timer_reg=entry_timer_reg)
        if q_tail is None:
            return None

    return _FastMultiPlan(
        n_lanes=n_lanes, mode_bits=mode_bits, W=W, G=G, lane_bytes=lane_bytes,
        planned_wide=planned_wide, batches=batches, planned_narrow=planned_narrow,
        meta_in_chunk0=meta_in_chunk0, early_meta_store=early_meta_store,
        meta_q=meta_q, inline_tail_lane=inline_tail_lane, q_tail=q_tail,
        n_slot_stores=store_idx, multi_lane_stores=multi_lane_stores,
        all_src=all_src, r_of_word=r_of_word,
    )


def _emit_fast_multi(kit: EpilogueKit, plan: KtimePlan, fp: _FastMultiPlan, *,
                     exit_yield: str, filtered: bool, preserve_addr: bool,
                     setup: Optional[_SlotSetup] = None,
                     block_end_word: Optional[int] = None,
                     timer_end_word: Optional[int] = None,
                     tail_direct_timer: bool = True) -> list[dict]:
    """Gather each disjoint set of banks before any of its store masks can reuse a predicate."""
    n_lanes, mode_bits, W, G, lane_bytes = fp.n_lanes, fp.mode_bits, fp.W, fp.G, fp.lane_bytes
    p0 = kit.p
    p_store = kit.p_lanes[5 if n_lanes == 8 else 4]
    rt, a = kit.r_tmp, kit.r_addr
    a_use = kit.r_spare[3] if preserve_addr else a
    use_mov64 = _spell.has_mov64(plan.arch)
    rows: list[dict] = []
    moves = 0
    pending_pairs = []
    sources = {**fp.all_src, 1: f"UR{kit.ur_exit}", 2: hex(FLAG_SENTINEL_ZERO), 3: f"UR{kit.ur_t}"}
    inline_tail = bool(fp.inline_tail_lane) and block_end_word is not None
    skip = {block_end_word, timer_end_word} if inline_tail else set()

    def gather(first: int, count: int, q: int, pred: int) -> None:
        nonlocal moves
        k = 0
        while k < count:
            word, dest = first + k, q + k
            src = sources.get(word, "RZ")
            k += 1
            if word in skip or src == f"R{dest}":
                continue
            if word == 0:
                rows.append(_gather_row(f"@P{pred} S2R R{dest}, SR_VIRTUALSMID"))
                continue
            pair = None
            if use_mov64 and k < count and dest % 2 == 0 and word + 1 not in skip:
                high = sources.get(word + 1, "RZ")
                if high != f"R{dest + 1}":
                    pair = _mov64_source(src, high)
            if pair is not None:
                if mode_bits == 256:
                    pending_pairs.append((len(rows), pred, moves, dest, src, high))
                move = f"MOV.64 R{dest}, {pair}"
                k += 1
            else:
                move = gather_move(dest, src, moves)
            rows.append(_gather_row(f"@P{pred} {move}"))
            moves += 1

    def finish_batch() -> None:
        # The exact scheduler charges MOV.64 a long tail before a 256-bit
        # store. Expand only pairs still close to the first store, counting
        # actual issued rows (including prior expansions) from the end.
        for i, pred, move, dest, lo, hi in reversed(pending_pairs):
            if len(rows) - i - 1 >= MOV64_STG256_TAIL:
                break
            rows[i:i+1] = [
                _gather_row(f"@P{pred} " + gather_move(dest, lo, move)),
                _gather_row(f"@P{pred} " + gather_move(dest + 1, hi, move + 1))]
        pending_pairs.clear()

    # Lanes 1..3 and 4..6 share three predicates. Lane 7 has its own.
    # The elected lane is lane 0 once the active-mask test has passed.
    assigned = [0, None, None, None, None]
    lane_reg = setup.lane if setup is not None else rt
    store_mask = None

    def lane_pred(lane: int) -> int:
        slot = lane if lane < 4 else lane - 3
        pred = kit.p_lanes[slot]
        if assigned[slot] != lane:
            rows.append(_row(f"ISETP.EQ.U32.AND P{pred}, PT, R{lane_reg}, {hex(lane)}, PT"))
            assigned[slot] = lane
        return pred

    def store_pred(lanes) -> int:
        nonlocal store_mask
        if len(lanes) == 1:
            return lane_pred(lanes[0])
        if store_mask == lanes:
            return p_store
        store_mask = lanes
        if _is_contiguous_lanes(lanes):
            cond = "PT"
            if lanes[0]:
                rows.append(_row(f"ISETP.GE.U32.AND P{p_store}, PT, R{lane_reg}, {hex(lanes[0])}, PT"))
                cond = f"P{p_store}"
            rows.append(_row(f"ISETP.LT.U32.AND P{p_store}, PT, R{lane_reg}, {hex(lanes[-1] + 1)}, {cond}"))
        else:
            # The planner keeps sparse masks within the first four lanes.
            preds = [f"P{lane_pred(lane)}" for lane in lanes]
            third, lut = (preds[2], "0xfe") if len(preds) == 3 else ("PT", "0xfc")
            rows.append(_row(f"PLOP3.LUT P{p_store}, PT, {preds[0]}, {preds[1]}, {third}, {lut}, 0x0"))
        return p_store

    def gather_lane(ch, bank, lane):
        word = ch["c"] * G + lane * W
        pred = lane_pred(lane)
        for half, q in enumerate(bank):
            if not (fp.meta_in_chunk0 and word == 0 and half == 0):
                gather(word + half * 4, 4, q, pred)

    def prepare(batch) -> None:
        for lane in (1, 2, 3):
            if any(lane in ch["lanes"] for ch, _ in batch):
                lane_pred(lane)
        lanes = batch[0][0]["lanes"]
        if len(lanes) > 1 and all(ch["lanes"] == lanes for ch, _ in batch):
            store_pred(lanes)

    first = fp.batches[0]
    early_gather = False
    if setup is not None:
        rows.append(_row(f"@P{p_store} BRA.U.ANY `({SLOT_SLOW_LABEL})"))
        rows.append(_row(_spell.mad_imm(rt, rt, plan.words_per_warp // W, setup.lane)))
    else:
        if filtered:
            rows += [
                _row(f"VOTE.ANY R{rt}, PT, P{p0}"),
                _row(f"ISETP.EQ.U32.AND P{p_store}, PT, R{rt}, RZ, PT"),
                _row(f"@P{p_store} BRA.U.ANY `({SLOT_DONE_LABEL})"),
            ]
        mask = hex((1 << n_lanes) - 1)
        rows += [
            _row(f"VOTE.ANY R{rt}, PT, PT"),
            _row(f"LOP3.LUT R{rt}, R{rt}, {mask}, RZ, 0xc0, !PT"),
            _row(f"ISETP.NE.U32.AND P{p_store}, PT, R{rt}, {mask}, PT"),
            _row(f"@P{p_store} BRA.U.ANY `({SLOT_SLOW_LABEL})"),
            _row(f"S2R R{rt}, SR_LANEID"),
        ]
        if fp.early_meta_store:
            rows.append(_store_row(kit, 128, 0, fp.meta_q, pred=p0, addr=a))
        elif 0 in first[0][0]["lanes"]:
            # This lane can gather while the lane-id read is outstanding.
            gather_lane(*first[0], 0)
            early_gather = True

    prepare(first)
    rows.append(_row(f"IMAD.WIDE.U32 R{a_use}, R{rt}, {hex(lane_bytes)}, R{a}"))
    if setup is not None:
        # Only a lane id kept in a reused gather bank needs a second home.
        lane_quad = setup.lane & ~3
        if ((n_lanes == 8 or len(fp.planned_wide) > 1)
                and (any(lane_quad in bk for _, bk in fp.planned_wide)
                     or any(lane_quad == q for _, _, q in fp.planned_narrow))):
            rows.append(_row(f"MOV R{rt}, R{setup.lane}"))
            lane_reg = rt
        if fp.early_meta_store:
            rows.append(_store_row(kit, 128, 0, fp.meta_q, pred=p0, addr=a_use))

    for i, batch in enumerate(fp.batches):
        if i:
            prepare(batch)
        active = {lane for ch, _ in batch for lane in ch["lanes"]}
        upcoming = fp.batches[i + 1] if i + 1 < len(fp.batches) else ()
        # Issue each new comparison as soon as its old lane finishes. Lane 7
        # can run between 4 and 5 to cover the remaining predicate latency.
        for lane in (0, 1, 2, 3, 4, 7, 5, 6):
            if lane in active:
                for j, (ch, bank) in enumerate(batch):
                    if early_gather and i == j == lane == 0:
                        continue
                    if lane in ch["lanes"]:
                        gather_lane(ch, bank, lane)
            if 1 <= lane <= 3 and lane + 3 in active:
                lane_pred(lane + 3)
            if lane == 1 and 7 in active:
                lane_pred(7)
            if 4 <= lane <= 6 and any(lane - 3 in ch["lanes"] for ch, _ in upcoming):
                lane_pred(lane - 3)

        finish_batch()
        # The banks are disjoint. Form even a sparse mask only after every
        # gather that could still need one of its predicates.
        for ch, bank in batch:
            pred = store_pred(ch["lanes"])
            rows.append(_store_row(kit, mode_bits, ch["c"] * G, bank[0],
                                   bank[1] if mode_bits == 256 else None, pred=pred, addr=a_use))

    for w0, count, q in fp.planned_narrow:
        gather(w0, count, q, p0)
        rows.append(_store_row(kit, 32 * count, w0, q, pred=p0, addr=a_use))

    if inline_tail:
        # The lane that stored this vector must overwrite its own timestamp.
        q_t = fp.q_tail
        p_end = lane_pred(fp.inline_tail_lane)
        word_rel = int(block_end_word) - fp.inline_tail_lane * W
        rows.append(_row(f"CS2R.32 R{q_t}, SR_CLOCKLO"))
        if timer_end_word is not None:
            if tail_direct_timer:
                rows.append(_row(f"CS2R.32 R{q_t + 1}, {GLOBALTIMER_SR}"))
            else:
                rows += [_row(f"S2UR UR{kit.ur_one}, {GLOBALTIMER_SR}"),
                         _row(f"MOV R{q_t + 1}, UR{kit.ur_one}")]
        rows.append(_store_row(kit, 32 if timer_end_word is None else 64, word_rel, q_t,
                               pred=p_end, addr=a_use))

    if exit_yield == EXIT_YIELD_WORK_FIRST:
        left = GATHER_YIELD_EVERY
        for i, row in enumerate(rows):
            # S2R and LDC need the scoreboard that a pinned control does not set.
            if row.get("gather") and "S2R " not in row["sass"] and "LDC " not in row["sass"]:
                left -= 1
                if left <= 0 and " STG." not in rows[i + 1]["sass"]:
                    row["control"] = dict(YIELD_POINT_CTRL)
                    left = GATHER_YIELD_EVERY

    rows.append(_row(f"BRA `({SLOT_DONE_LABEL})"))
    return rows


def _choose_fast_multi(kit: EpilogueKit, plan: KtimePlan, src: dict, inplace: dict, *,
                       skip_words: Sequence[int], exit_yield: str,
                       meta_pre: Optional[tuple], filtered: bool,
                       preserve_addr: bool, prefer_128: bool,
                       inline_tail_words: Sequence[int] = (),
                       entry_timer_reg: Optional[str] = None) -> Optional[_FastMultiPlan]:
    """Select the lowest-cost feasible (n_lanes, mode_bits) fast exit plan."""
    finalists = []
    best = None
    for n_lanes, mode_bits in ((8, 256), (8, 128), (4, 256), (4, 128)):
        if prefer_128 and mode_bits == 256:
            continue
        fp = _plan_fast_multi(
            kit, plan, src, inplace, n_lanes=n_lanes, mode_bits=mode_bits,
            skip_words=skip_words, meta_pre=meta_pre,
            inline_tail_words=inline_tail_words, entry_timer_reg=entry_timer_reg)
        if fp is None:
            continue
        # An explicit 256-bit request takes precedence, then the store
        # count. Only ties need a trial emission to compare issue cost.
        score = (bool(kit.join_banks and mode_bits != 256), fp.n_slot_stores)
        if best is None or score < best:
            best, finalists = score, [fp]
        elif score == best:
            finalists.append(fp)
    if len(finalists) <= 1:
        return finalists[0] if finalists else None

    def issue_cost(fp):
        trial = _emit_fast_multi(kit, plan, fp, exit_yield=exit_yield,
                                 filtered=filtered, preserve_addr=preserve_addr)
        # Charge MOV.64 one extra cycle in the estimate. Count the load and
        # the extra setup and predicate reload for lanes four through seven.
        cycles = len(trial) + sum("MOV.64 " in row["sass"] for row in trial)
        cycles += int(fp.mode_bits == 256 and kit.mem_desc is None)
        cycles += 2 if fp.n_lanes == 8 else 0
        return cycles, len(trial)

    return min(finalists, key=issue_cost)


def _slot_variants(kit, plan, shard_points, *, extra_words, skip_words, meta_pre,
                   exit_yield, early_words, can_fast, filtered, preserve_addr, prefer_128,
                   inline_tail_words=(), entry_timer_reg=None):
    """Return the winning layout and the fallback needed for a partial mask.

    The one-lane gather consumes its source maps. Only copy them if we also
    need the original R homes to place a multi-lane store.
    """
    src, inplace = _slot_sources(shard_points, extra_words)
    slow = _single_lane_slot_rows(
        kit, plan, src.copy() if can_fast else src, inplace.copy() if can_fast else inplace,
        skip_words=(*skip_words, *inline_tail_words), exit_yield=exit_yield,
        meta_pre=meta_pre, early_words=early_words)
    if not can_fast:
        return None, slow
    stores = sum(" STG" in row["sass"] for row in slow)
    if stores < 3:
        return None, slow
    fp = _choose_fast_multi(
        kit, plan, src, inplace, skip_words=skip_words, exit_yield=exit_yield,
        meta_pre=meta_pre, filtered=filtered, preserve_addr=preserve_addr,
        prefer_128=prefer_128, inline_tail_words=inline_tail_words,
        entry_timer_reg=entry_timer_reg)
    if fp is None or stores - fp.n_slot_stores < (1 if _spell.has_mov64(plan.arch) else 2):
        return None, slow
    return fp, slow


def _slot_branches(fast, slow, lead=()):
    """Label the fallback and charge only one branch's gathers to the planner."""
    for row in slow:
        row.pop("gather", None)
    fallback = [*lead, *slow]
    fallback[0]["label"] = SLOT_SLOW_LABEL
    return fast + fallback


def slot_store_rows(kit: EpilogueKit, plan: KtimePlan,
                    shard_points: list[PlannedPoint], *,
                    exit_word0: int, n_exits: int,
                    extra_words: Sequence[tuple] = (),
                    skip_words: Sequence[int] = (),
                    exit_yield: str = EXIT_YIELD_DEFAULT,
                    meta_pre: Optional[tuple] = None,
                    early_words: Sequence[int] = (),
                    allow_fast_multi: bool = True) -> list[dict]:
    """A standalone slot store. The capacity estimate requests the one-lane cost."""
    _need_block_kit(kit)
    del exit_word0, n_exits  # Exit words are zero or folded via extra_words.
    fp, slow = _slot_variants(
        kit, plan, shard_points, extra_words=extra_words,
        skip_words=(*skip_words, *_captured_words(shard_points)),
        meta_pre=meta_pre, exit_yield=exit_yield, early_words=early_words,
        can_fast=allow_fast_multi and _can_fast_multi(kit, plan, shard_points),
        filtered=False, preserve_addr=False, prefer_128=False)
    if fp is None:
        return slow
    fast = _emit_fast_multi(kit, plan, fp, exit_yield=exit_yield,
                            filtered=False, preserve_addr=False)
    done = _row("NOP")
    done["label"] = SLOT_DONE_LABEL
    return _slot_branches(fast, slow) + [done]


class _Gather:
    """The gather of one slot: groups of ``per`` words moved into a bank and stored.

    The bank rotation: a bank is written again only after every other bank took a
    group, so a gather never waits on the store just before it. A bank holding an R home not
    yet gathered is not ready until that home is."""

    def __init__(self, kit: EpilogueKit, src: dict, *, done: set, runs: list, frag: dict,
                 meta_pre: Optional[tuple], exit_yield: str, arch: Optional[str] = None):
        self.kit, self.src, self.done, self.frag = kit, src, done, frag
        self.meta_pre, self.exit_yield, self.arch = meta_pre, exit_yield, arch
        self.per, self.seg = BANK_WORDS[kit.store_bits], SEG_REGS[kit.store_bits]
        self.release = _bank_release(kit, runs)
        self.rank = {bank: k for k, bank in enumerate(kit.r_banks)}
        self.blocked = _bank_frags(kit, frag)
        self.gathered: set = set()
        self.n_stores = len(runs)
        self.moves = 0
        # A yield point due on a group's last move rides the next move instead.
        self.yield_due = False
        self.rows: list[dict] = []

    def lru(self, n: int = 1) -> list:
        """The ``n`` banks read longest ago that hold no home still to gather."""
        return sorted((bk for bk in self.kit.r_banks
                       if self.blocked.get(bk, set()) <= self.gathered),
                      key=lambda bk: (self.release[bk], self.rank[bk]))[:n]

    def has_value(self, w: int) -> bool:
        return w not in self.done and (w < META_WORDS or w in self.src)

    def units(self, g: int) -> list[tuple[int, int]]:
        """[(first word, words)] stored for group ``g``; a unit's words are all gathered (zeros
        as MOV R, RZ)."""
        per = self.per
        words = list(range(g * per, (g + 1) * per))
        values = [w for w in words if self.has_value(w)]
        if not values:
            return []
        if not any(w in self.done for w in words) and 2 * len(values) > per:
            return [(words[0], per)]
        out: list[tuple[int, int]] = []
        k = 0
        while k < per:
            half = words[k:k + 4]
            if (per == 8 and k % 4 == 0 and not any(w in self.done for w in half)
                    and sum(1 for w in half if self.has_value(w)) >= 3):
                out.append((half[0], 4))
                k += 4
                continue
            if (words[k] % 2 == 0 and k + 1 < per
                    and self.has_value(words[k]) and self.has_value(words[k + 1])):
                out.append((words[k], 2))
                k += 2
                continue
            if self.has_value(words[k]):
                out.append((words[k], 1))
            k += 1
        return out

    def reg(self, bank: tuple, w: int) -> int:
        k = w % self.per
        return bank[k // self.seg] + k % self.seg

    def value(self, w: int) -> str:
        """Word ``w``'s source: the meta words, else its home or extra word, else zero."""
        if w == 1:
            return f"UR{self.kit.ur_exit}"
        if w == 2:
            return hex(FLAG_SENTINEL_ZERO)
        if w == 3:
            return f"UR{self.kit.ur_t}"
        return self.src.get(w, "RZ")

    def fill(self, g: int, bank: tuple, *, for_256: bool = False) -> list[dict]:
        """The moves that gather group ``g`` into ``bank``."""
        use_mov64 = _spell.has_mov64(self.arch) and not for_256
        out = []
        for w0, n in self.units(g):
            idx = 0
            while idx < n:
                w = w0 + idx
                r = self.reg(bank, w)
                if self.meta_pre is not None and w < META_WORDS:
                    idx += 1
                    continue       # gathered at the block's start
                if w == 0:
                    out.append(_gather_row(f"S2R R{r}, SR_VIRTUALSMID"))
                    idx += 1
                    continue
                value = self.value(w)
                if value == f"R{r}":
                    idx += 1
                    continue       # THE HOLE FILL: a home in its place
                can64 = False
                src64 = None
                if (use_mov64 and idx + 1 < n and r % 2 == 0
                        and self.reg(bank, w + 1) == r + 1):
                    w1 = w + 1
                    if not (self.meta_pre is not None and w1 < META_WORDS) and w1 != 0:
                        v1 = self.value(w1)
                        if v1 != f"R{r + 1}":
                            src64 = _mov64_source(value, v1)
                            if src64 is not None:
                                can64 = True
                if can64:
                    out.append(_gather_row(f"MOV.64 R{r}, {src64}"))
                    step = 2
                else:
                    out.append(_gather_row(gather_move(r, value, self.moves)))
                    step = 1
                self.moves += 1
                if self.moves % GATHER_YIELD_EVERY == 0:
                    self.yield_due = True
                # An LDC needs the scoreboard that a pinned control does not set, so the yield
                # waits for the next move.
                if (self.exit_yield == EXIT_YIELD_WORK_FIRST and self.yield_due
                        and idx + step < n and not out[-1]["sass"].startswith("LDC ")):
                    out[-1]["control"] = dict(YIELD_POINT_CTRL)
                    self.yield_due = False
                idx += step
        return out

    def store(self, g: int, bank: tuple) -> list[dict]:
        return [_store_row(self.kit, 32 * n, w0, self.reg(bank, w0),
                           self.reg(bank, w0 + 4) if n == 8 else None)
                for w0, n in self.units(g)]

    def emit(self, g: int, bank: tuple) -> None:
        """Gather and store group ``g`` from ``bank``; the bank was read last by its store."""
        self.rows += self.fill(g, bank, for_256=(self.kit.store_bits == 256))
        self.gathered.update(w for w0, n in self.units(g) for w in range(w0, w0 + n))
        stores = self.store(g, bank)
        self.rows += stores
        self.release[bank] = self.n_stores + len(stores) - 1
        self.n_stores += len(stores)

    def can_join(self, g: int) -> bool:
        """Two full aligned groups join into one 256-bit store only when asked and with enough
        quads: sgemm on B300 with three quads joined in pairs waited on every previous store
        (1609 cy vs 863 as 128-bit stores)."""
        kit, per = self.kit, self.per
        return (kit.store_bits == 128 and kit.desc_bank is not None and bool(kit.join_banks)
                and len(kit.r_banks) >= kit.join_banks and g % 2 == 0
                and self.units(g) == [(g * per, per)]
                and self.units(g + 1) == [((g + 1) * per, per)]
                and len(self.lru(2)) == 2)

    def emit_joined(self, g: int) -> None:
        per = self.per
        first, second = self.lru(2)
        self.rows += (self.fill(g, first, for_256=True)
                      + self.fill(g + 1, second, for_256=True))
        self.rows.append(_store_row(self.kit, 256, g * per, first[0], second[0]))
        self.gathered.update(range(g * per, (g + 2) * per))
        self.release[first] = self.release[second] = self.n_stores
        self.n_stores += 1

    def hole_banks(self) -> dict:
        """THE HOLE FILL: {group: bank} for a group whose gathered R homes all sit at their own
        positions in one bank quad. The group goes out from that quad, its other words moved
        into the holes; those groups go first, their stores waiting on no bank."""
        per = self.per
        by_base = {bk[0]: bk for bk in self.kit.r_banks}
        in_group: dict = {}
        for w, r in self.frag.items():
            in_group.setdefault(w // per, []).append((w, r))
        out: dict = {}
        for g, ws in in_group.items():
            words = set(range(g * per, (g + 1) * per))
            if words & self.done:
                continue
            best = None
            for q in {r - w % per for w, r in ws if (r - w % per) % 4 == 0}:
                bk = by_base.get(q)
                mine = [(w, r) for w, r in ws if q <= r < q + 4]
                # Every home of this group in q sits at its own position, and no other
                # group's home lives in q.
                if (bk is None or any(r - q != w % per for w, r in mine)
                        or not self.blocked.get(bk, set()) <= words):
                    continue
                if best is None or len(mine) > best[0]:
                    best = (len(mine), bk)
            if best is not None:
                out[g] = best[1]
        return out


def entry_mask_rows(kit: EpilogueKit) -> list[dict]:
    """The entry row of a function with a non-uniform EXIT: the launched lanes, read off the
    active mask at row 0, where every launched lane is active."""
    if kit.ur_rem is None:
        return []
    return [_row(f"VOTEU.ANY UR{kit.ur_rem}, UPT, PT")]


ZERO_LADDER_LABEL = "ktime_zero_ladder"


def zero_ladder_rows(zeros, exit_rows, *,
                     exit_yield: str = EXIT_YIELD_DEFAULT) -> tuple:
    """Zero ladder: per EXIT, the ladder zeros it needs, run after the final EXIT and
    branching back to the block.

    Nested zero sets share one chain, each EXIT entering at its first zero and falling
    through the rest; sets that do not nest take a chain each. -> (rows, {exit row: entry
    label}); an EXIT with nothing to zero is not in the map. Rows are SCHED: a zero may
    need a wait on a write still in flight.
    """
    need: dict = {}
    text_of: dict = {}
    for z in zeros:
        text_of[z.unit] = z.text
        for x in z.exits:
            need.setdefault(int(x), set()).add(z.unit)
    by_set: dict = {}
    for x in sorted(need):
        by_set.setdefault(frozenset(need[x]), []).append(x)
    chains: list = []
    for s in sorted(by_set, key=lambda s: (-len(s), sorted(s))):
        for ch in chains:
            if s <= ch[-1]:
                ch.append(s)
                break
        else:
            chains.append([s])

    def order(units) -> list:
        return sorted(units, key=lambda u: (not u.startswith("UR"),
                                            int(u.lstrip("UR"))))
    rows, entry = [], {}
    for c, ch in enumerate(chains):
        for k, s in enumerate(ch):
            part = order(s - (ch[k + 1] if k + 1 < len(ch) else frozenset()))
            label = f"{ZERO_LADDER_LABEL}_{c}_{k}"
            for x in by_set[s]:
                entry[x] = label
            zeros = [_row(text_of[u]) for u in part]
            if zeros:
                zeros[0]["label"] = label
            rows += zeros
        rows.append(_row(f"BRA `({EXIT_BLOCK_LABEL})"))
    for r in rows:
        r["attrs"] = EXIT_YIELD_ATTR[exit_yield]
    unknown = set(entry) - set(int(x) for x in exit_rows)
    if unknown:
        raise KtimeError("ktime_sched_verify",
                         f"a ladder zero names EXIT row(s) {rows_list(sorted(unknown))} "
                         f"that are not EXITs of the function (driver bug)")
    return rows, entry


def exit_site_rows(kit: EpilogueKit, exit_id: int,
                   guard: str | tuple | None, *,
                   fallthrough: bool = False,
                   uniform: bool = True,
                   target: str = EXIT_BLOCK_LABEL,
                   arch: Optional[str] = None,
                   join: Optional[int] = None) -> list[dict]:
    """The rows in front of one EXIT row, or of a row a copy of its site goes in front of.

    ``exit_id`` is 1-based in EXIT row order (0 is the unfired sentinel). ``guard``: the
    EXIT's guard, or a tuple of guards a leaving lane passes all at once (``("@P0", "@!UP0")``,
    cfgfacts._site_copies). ``target`` is the block or this EXIT's zero-ladder entry.
    ``fallthrough``: the unguarded EXIT the block sits in front of, which needs only the UMOV.
    ``uniform`` False counts the leaving lanes off ``kit.ur_rem`` and branches only when none
    remain; where the ballot needs several guards or a UP, ``join`` is the vector P dead there
    that PLOP3s join them in (join_rows).

    The UMOV between an UP writer and its BRA.U is the vote spacer, pinned so the branch
    reads UP at least 12 cycles later; the counted VOTEU.ANY is pinned too. These gaps are
    hard needs: a stale UP sent a warp with live lanes to the block and hung H100 shards.
    Without a uniform branch (sm_75/sm_80) the vote lands in a vector predicate
    and the rows stay SCHED; driver.exit_vote_guard audits them.

    THE UP SAVE: with ``kit.up_saved`` a guarded site's vote writes a UP the kernel keeps
    live, so the site is a pinned NOP, the save, the vote, the spacer, the branch and the
    restore. On the branch the whole warp leaves and the UPs are never read again; where the
    warp stays, the restore puts every UP back before the EXIT. The NOP holds the save 5 cycles
    behind the kernel's last predicate write (EXIT_UP_SETTLE_CTRL) and the restore is pinned
    (EXIT_UP_RESTORE_CTRL); the save stays SCHED, as the vote does, so a scoreboarded writer's
    wait lands on it.

    THE P SAVE: with ``kit.p_saved`` every site counts and its completion test writes a
    vector P the kernel keeps live, so _counting_site_rows saves that P in ``kit.r_save`` ahead of
    the ballot and restores it after the branch, only on P_SAVE_ARCHES.
    """
    ub = _spell.has_uniform_branch(arch) and not kit.vote_p
    _need_block_kit(kit)
    set_word = _row(f"UMOV UR{kit.ur_exit}, {hex(exit_id)}")
    guards = (guard,) if isinstance(guard, str) else tuple(guard or ())
    if not uniform and not fallthrough:
        return _counting_site_rows(kit, guards, set_word, target, ub, join, arch)
    if len(guards) > 1:
        raise KtimeError("ktime_exit_block",
                         f"a warp-uniform EXIT's site has one guard, not {guards} (driver bug)")
    guard = guards[0] if guards else None
    if fallthrough:
        if guard or not uniform:
            raise KtimeError(
                "ktime_exit_block",
                f"a {'guarded' if guard else 'non-uniform'} EXIT "
                f"({guard or 'lanes may leave while others go on'}) cannot "
                "fall through into the exit block: lanes that stay would "
                "store (driver bug)")
        return [set_word]
    if kit.p_saved:
        raise KtimeError("ktime_exit_block",
                         "the epilogue kit saves a predicate around the counting sites' completion "
                         "test, and this site is a warp-uniform one, which counts nothing (driver "
                         "bug)")
    if not guard:
        return [set_word, _row(f"BRA `({target})")]
    if kit.up is None:
        raise KtimeError(
            "ktime_no_budget",
            f"the EXIT is guarded ({guard}) and the epilogue kit has no "
            "free UP for the all-lanes vote")
    pred = guard[1:]
    if kit.up_saved and not (ub and arch in UP_SAVE_ARCHES
                             and re.fullmatch(r"@!?P[0-6]", guard)):
        raise KtimeError("ktime_exit_block",
                         f"the epilogue kit saves the uniform predicates around a guarded EXIT's "
                         f"vote, which takes a branch on a UP, ptxas's UP2UR.B3 / UR2UP .B3 pair "
                         f"(on {', '.join(UP_SAVE_ARCHES)}, not {arch!r}) and an EXIT guarded "
                         f"by a vector P (not {guard!r}) (driver bug)")
    if not ub:
        return [_row(f"VOTE.ALL P{kit.up}, {pred}"), set_word,
                _row(f"@P{kit.up} BRA `({target})")]
    site = [_row(f"VOTEU.ALL UP{kit.up}, {pred}"), _vote_spacer(set_word),
            _row(f"BRA.U UP{kit.up}, `({target})")]
    if not kit.up_saved:
        return site
    return ([_up_settle_row(), _up_save_row(kit.ur_save)] + site
            + ([_up_restore_row(kit.ur_save)] if EXIT_UP_RESTORE else []))


def _vote_spacer(set_word: dict) -> dict:
    """The exit-word UMOV pinned between an UP writer and its BRA.U."""
    spacer = _row(set_word["sass"], control=dict(EXIT_VOTE_SPACER_CTRL))
    spacer["spacer"] = True
    return spacer


def _up_settle_row() -> dict:
    """THE UP SAVE's pinned NOP, which holds the save behind the kernel's last predicate write."""
    row = _row("NOP", control=dict(EXIT_UP_SETTLE_CTRL))
    row["up_settle"] = True
    return row


def _up_save_row(ur: int) -> dict:
    """THE UP SAVE's save, SCHED like the vote behind it."""
    row = _row(up_save_text(ur))
    row["up_save"] = True
    return row


def _up_restore_row(ur: int) -> dict:
    """THE UP SAVE's restore, pinned (EXIT_UP_RESTORE_CTRL), on the path where the warp stays."""
    row = _row(up_restore_text(ur), control=dict(EXIT_UP_RESTORE_CTRL))
    row["up_restore"] = True
    return row


def _counting_site_rows(kit: EpilogueKit, guards: tuple, set_word: dict, target: str,
                        ub: bool, join: Optional[int], arch: Optional[str]) -> list[dict]:
    """A site of a function with a non-uniform EXIT: one ULOP3 removes the leaving lanes from
    the remaining set and says whether any remain; the rows carry YIELD1 on the assumption
    that the rest of this warp then does not run between the ballot and the
    branch, so no row after the ballot, up to the branch, may wait on a scoreboard (the ballot
    may: its wait is spent before it issues). A lane leaves under every one of ``guards`` at
    once; where that is more than one vector P, or a UP, PLOP3s join them in ``join``, a vector P
    dead there, so another group of the warp cannot change it, and the site ballots that P
    (join_rows). With ``kit.p_saved`` (THE P SAVE)
    the completion test's vector P is one the kernel keeps live: a P2R saves it in
    ``kit.r_save`` right before the ballot and an ISETP restores it right after the branch,
    where the lanes stay (EXIT_P_RESTORE False, a test's switch, leaves the restore out). The
    save goes ahead of the ballot because the rule above assumes no row after the ballot, up to
    the branch, waits on a scoreboard, and a P2R behind a scoreboarded writer of Pk still in flight
    (a SYNCS try-wait, a DSETP) would."""
    if kit.up_saved:
        raise KtimeError("ktime_exit_block",
                         "a counting site cannot save the uniform predicates: another group "
                         "of the warp may be at any row between the save and the restore "
                         "(driver bug)")
    if kit.p_saved and (ub or arch not in P_SAVE_ARCHES):
        raise KtimeError("ktime_exit_block",
                         f"the epilogue kit saves a predicate around a counting site's "
                         f"completion test, which takes the test in a vector P and ptxas's "
                         f"P2R / ISETP.NE pair (on {', '.join(P_SAVE_ARCHES)}, not {arch!r}) "
                         f"(driver bug)")
    if target != EXIT_BLOCK_LABEL:
        raise KtimeError(
            "ktime_exit_block",
            "a counting site branches to the block itself: a lane that "
            "left at another site may have captured, so no zero ladder "
            "(driver bug)")
    if kit.up is None or kit.ur_rem is None:
        raise KtimeError(
            "ktime_no_budget",
            f"the EXIT is not warp-uniform and the epilogue kit has no "
            f"{'UP' if kit.up is None else 'UR'} for the remaining-lanes "
            "count")
    head, guard = [], guards[0] if guards else None
    if needs_join(guards):
        if join is None:
            raise KtimeError("ktime_exit_block",
                             f"a counting site under {' and '.join(guards)} needs a vector P to "
                             f"join them in, and the kit gives it none (driver bug)")
        head, guard = join_rows(guards, join), f"@P{join}"
    vote = _row(f"VOTEU.ANY UR{kit.ur_t}, UPT, {guard[1:] if guard else 'PT'}")
    if ub:
        vote = _row(vote["sass"], control=dict(EXIT_COUNT_VOTE_CTRL))
        vote["vote"] = True
        rows = [vote,
                _row(f"ULOP3.LUT UP{kit.up}, UR{kit.ur_rem}, UR{kit.ur_rem}, "
                     f"UR{kit.ur_t}, URZ, 0x30, !UPT"),
                _vote_spacer(set_word),
                _row(f"BRA.U !UP{kit.up}, `({EXIT_BLOCK_LABEL})")]
    else:
        rows = [vote,
                _row(f"ULOP3.LUT UR{kit.ur_rem}, UR{kit.ur_rem}, "
                     f"UR{kit.ur_t}, URZ, 0x30, !UPT"),
                _row(f"ISETP.EQ.U32.AND P{kit.up}, PT, RZ, UR{kit.ur_rem}, PT"),
                set_word,
                _row(f"@P{kit.up} BRA `({EXIT_BLOCK_LABEL})")]
        if kit.p_saved:
            # THE P SAVE: Pk is live in the kernel, so it is saved ahead of the ballot,
            # where any wait for Pk's last writer falls outside the ballot-to-branch window, and
            # restored on the path where the lanes stay.
            rows = ([_p_save_row(kit.r_save, kit.up)] + rows
                    + ([_p_restore_row(kit.r_save, kit.up)] if EXIT_P_RESTORE else []))
    rows = head + rows
    for r in rows:
        # The pinned vote and spacer already issue at yield 1. THE P SAVE's restore takes the
        # branch's control (SCHED) and attrs, so Emitter._insert_grouped puts the branch and the
        # restore in one insert op: the editor anchors an inserted branch's target when its op
        # goes in, and no later op may insert between the two (sassedit/edits.py,
        # _annotate_inserted_branch_targets). emit_exit._check_p_save_site refuses otherwise.
        if r["control"] is None:
            r["attrs"] = EXIT_YIELD_ATTR[EXIT_YIELD_FREE_WARP]
    return rows


def _p_save_row(r: int, p: int) -> dict:
    """THE P SAVE's save, SCHED, ahead of the site's ballot. A P2R lost no write of
    another predicate in flight across it, and the value it read was right (sass-isa/tools/
    stall/P2R_SEMANTICS.md lines 111-113, "P2R needs nothing", measured on the B300). The
    scheduler's model has it read only the predicates its mask names
    (sass-isa/tools/stall/analyze_deps.py, ``_bank_move``, which takes masks up to 0x7f), so the
    scheduler times it behind the kernel's last write of Pk like any reader: a scoreboarded
    writer by a wait on the save itself, before the ballot, and a fixed-latency one by distance,
    which the verifier checks on the shipped words. The
    completion test writes Pk three rows later, which the same model orders after the save's
    read like any write after a read."""
    row = _row(p_save_text(r, p))
    row["p_save"] = True
    return row


def _p_restore_row(r: int, p: int) -> dict:
    """THE P SAVE's restore, SCHED, on the path where the lanes stay: a plain
    fixed-latency ISETP, which the scheduler times behind the save's write of the R and ahead
    of every later reader of the P, as it times any ISETP of ours."""
    row = _row(p_restore_text(r, p))
    row["p_restore"] = True
    return row


def _plop3_and(*guards: Optional[str]) -> int:
    """PLOP3's LUT for the AND of up to three guards (``@P1``, ``@!P0``, ``@!UP0``) as its
    sources in order, a None source (PT) ignored: bit ``x << 2 | y << 1 | z`` is the result for
    inputs x, y, z. The sources go in unnegated (_plop3_source); the LUT holds each ``!``."""
    def holds(i: int) -> bool:
        return all(bool(i & (4 >> k)) == (not g.startswith("@!"))
                   for k, g in enumerate(guards) if g)
    return sum(1 << i for i in range(8) if holds(i))


def _plop3_source(guard: Optional[str]) -> str:
    """A guard as an unnegated PLOP3 source: ``@!UP0`` -> ``UP0``; None -> ``PT``."""
    return guard.lstrip("@!") if guard else "PT"


# A guard on a vector P, which a ballot reads, and one on a UP, which it cannot.
_P_GUARD = re.compile(r"@!?P[0-6T]")
_UP_GUARD = re.compile(r"@!?UP[0-6T]")


def needs_join(guards: tuple) -> bool:
    """Does a ballot under every one of ``guards`` at once need them joined in a vector P
    first? Yes for more than one, or for one on a UP: a VOTEU.ANY reads one vector P."""
    return len(guards) > 1 or any(not _P_GUARD.fullmatch(g) for g in guards)


def join_rows(guards: tuple, p: int) -> list[dict]:
    """PLOP3s that set vector P ``p`` where every one of ``guards`` holds: vector Ps go in
    the first two sources and a UP in the third, and from the second PLOP3 on ``p`` itself takes
    the first, so any number of guards chain."""
    vecs = [g for g in guards if _P_GUARD.fullmatch(g)]
    ups = [g for g in guards if _UP_GUARD.fullmatch(g)]
    if len(vecs) + len(ups) != len(guards):
        raise KtimeError("ktime_exit_block",
                         f"a counting site's guards {guards} are not all vector Ps and UPs "
                         f"(driver bug)")
    rows: list[dict] = []
    while not rows or vecs or ups:
        a = f"@P{p}" if rows else (vecs.pop(0) if vecs else None)
        b = vecs.pop(0) if vecs else None
        c = ups.pop(0) if ups else None
        rows.append(_row(f"PLOP3.LUT P{p}, PT, {_plop3_source(a)}, {_plop3_source(b)}, "
                         f"{_plop3_source(c)}, {hex(_plop3_and(a, b, c))}, 0x0"))
    return rows


def _slot_setup(kit: EpilogueKit, fp: _FastMultiPlan, n_exits: int,
                start_fold_case: Optional[str]) -> Optional[_SlotSetup]:
    """Keep the setup out of all live values, including the shadow stores."""
    # Slot math may borrow the exit and timer registers, so keep all
    # of them out of the lane and vote temporaries for every block shape.
    forbidden = {kit.r_addr, kit.r_addr + 1, kit.r_tmp, kit.r_exit_clock,
                 kit.r_stamp, kit.r_timer, kit.r_rank, kit.r_aux}
    forbidden.update(fp.r_of_word.values())
    forbidden.update(kit.r_held_user)
    if kit.r_exit_addr is not None:
        forbidden.update((kit.r_exit_addr, kit.r_exit_addr + 1))
    if fp.meta_q is not None:
        forbidden.update(range(fp.meta_q, fp.meta_q + 4))

    # Prefer free singles, then banks untouched by the gathers.
    clean = [r for r in kit.r_fast_scratch if r not in forbidden]
    if len(clean) < 2:
        used = {q for _, bank in fp.planned_wide for q in bank}
        used.update(q for _, _, q in fp.planned_narrow)
        if fp.q_tail is not None:
            used.add(fp.q_tail & ~3)
        quads = (q for bank in kit.r_banks for q in bank)
        for q in sorted(quads, key=used.__contains__):
            for r in range(q, q + 4):
                if r not in forbidden and r not in clean:
                    clean.append(r)
            if len(clean) >= 2:
                break
    if not clean or (start_fold_case == "ur_clk" and len(clean) < 2):
        return None
    lane = clean[0]
    vote = clean[1] if len(clean) >= 2 else lane
    # A guarded exit can leave holes among the lowest lanes. Rank the
    # remaining lanes if two temporaries can hold their rank and count.
    ranked = n_exits > 1 and vote != lane
    desc = kit.desc_bank if fp.mode_bits == 256 and kit.mem_desc is None else None
    return _SlotSetup(lane, vote, fp.n_lanes, kit.p_lanes[5 if fp.n_lanes == 8 else 4], ranked, desc)


def build_exit_block(kit: EpilogueKit, plan: KtimePlan,
                     shard_points: list[PlannedPoint], grid, block, *,
                     exit_word0: int, n_exits: int, settle_ns: int = 0,
                     extra_words: Sequence[tuple] = (),
                     skip_words: Sequence[int] = (),
                     exit_yield: str = EXIT_YIELD_DEFAULT,
                     block_start_word: Optional[int] = None,
                     block_end_word: Optional[int] = None,
                     timer_start_word: Optional[int] = None,
                     timer_end_word: Optional[int] = None,
                     smem_ring: Optional[SmemRingPlan] = None,
                     copy_warnings: Optional[list] = None,
                     rank_word: Optional[int] = None,
                     early_words: Sequence[int] = (),
                     entry_timer_reg: Optional[str] = None) -> list[dict]:
    """The one store block of a shard: exit stamp, slot math, block-start stamp (and timer),
    optional NANOSLEEP settle, the whole slot, the fired exit's stamp, block-end stamp.

    The storing lane is elected, never lane 0 by number: after a partial exit lane 0 may be
    gone. The fired exit's word is a runtime value, so the stamp goes through the address
    pair and two rows move it back (the ``[Raddr.64+URe]`` form faulted on B200). Timer
    reads follow each clock read before either store. In counted mode the rank goes out
    twice, first and last store, so the host can discard a ring slot two warps interleaved
    in. Every row is SCHED except the pinned exit CS2R and the NANOSLEEP chain.
    """
    _check_block_inputs(kit, plan, exit_yield)
    timers = (timer_start_word is not None, timer_end_word is not None)
    if any(timers) and (block_start_word is None or block_end_word is None or not all(timers)):
        raise KtimeError(
            "ktime_sched_verify",
            "the timer words ride beside the block's start and end stamps: "
            "give both timer words with both block words, or neither "
            "(driver bug)")
    stamp = _exit_stamp(kit, exit_word0, n_exits, timer_start_word)
    # A drained ring has no copy into the record (and refuses a counted filter).
    drain = smem_ring.drain if smem_ring is not None else None
    # Counted mode: the lanes copy needs the slot in every lane.
    broadcast = (smem_ring is not None and drain is None and smem_ring.copy_mode != "single"
                 and len(kit.r_spare) >= 4 and kit.p2 is not None and plan.warps.counted)
    has_smem_copy = smem_ring is not None and not smem_ring.is_global and drain is None
    copy_mode = None
    if has_smem_copy:
        copy_mode = ring_copy_mode(kit, smem_ring, copy_warnings,
                                   counted=plan.warps.counted and not broadcast)
    preserve_addr = has_smem_copy and copy_mode != "single"
    prefer_128 = has_smem_copy and kit.mem_desc is None and not kit.join_banks

    # Pre-plan multi-lane fast exit (4-lane or 8-lane) with folded exit/start stamps and
    # same-lane inline tail so setup (SR_VIRTUALSMID, VOTE/LOP3/ISETP, lane_id, single IMAD.WIDE)
    # can be hoisted cleanly into the slot math's shadow.
    can_fast = _can_fast_multi(kit, plan, shard_points, preserve_addr=preserve_addr)
    skip_words = (*skip_words, *_captured_words(shard_points))
    eff_extra = list(extra_words)
    eff_skip = [int(w) for w in skip_words]
    exit_folded = False
    exit_sel_shadow: list[dict] = []
    exit_sel_post: list[dict] = []
    start_folded = False
    start_fold_case: Optional[str] = None
    start_fold_reg: Optional[int] = None

    if can_fast and exit_word0 + n_exits <= plan.words_per_warp:
        if n_exits == 1:
            clk_src = (f"R{kit.r_exit_clock}" if kit.r_exit_clock is not None
                       else f"UR{kit.ur_clk}")
            eff_extra.append((int(exit_word0) - META_WORDS, clk_src))
            exit_folded = True
        elif (n_exits == 2 and kit.r_exit_addr is not None and kit.r_exit_clock is not None
              and kit.r_timer not in (kit.r_exit_addr, kit.r_exit_addr + 1)):
            ea = kit.r_exit_addr
            p1, p2 = kit.p_lanes[1], kit.p_lanes[2]
            exit_sel_shadow = [
                _row(f"MOV R{ea}, UR{kit.ur_exit}"),
                _row(f"ISETP.EQ.U32.AND P{p1}, PT, R{ea}, 0x1, PT"),
                _row(f"ISETP.EQ.U32.AND P{p2}, PT, R{ea}, 0x2, PT"),
            ]
            exit_sel_post = [
                _row(f"SEL R{ea}, R{kit.r_exit_clock}, RZ, P{p1}"),
                _row(f"SEL R{ea + 1}, R{kit.r_exit_clock}, RZ, P{p2}"),
            ]
            eff_extra.extend([(int(exit_word0) - META_WORDS, f"R{ea}"),
                              (int(exit_word0) + 1 - META_WORDS, f"R{ea + 1}")])
            exit_folded = True

    # A late, separate exit store belongs after the elected lane has zeroed
    # the exit words. A different lane must never race it or branch past it.
    can_fast = can_fast and (exit_folded or stamp.early)
    if can_fast and block_start_word is not None and not stamp.by_word:
        if (timer_start_word is not None and kit.r_stamp is not None
                and kit.r_timer == kit.r_stamp + 1 and plan.arch in UR_BASE_STG_ARCHES
                and (entry_timer_reg is None or f"R{kit.r_timer}" != entry_timer_reg)):
            start_folded = True
            start_fold_case = "pair"
            eff_extra.extend([(int(block_start_word) - META_WORDS, f"R{kit.r_stamp}"),
                              (int(timer_start_word) - META_WORDS, f"R{kit.r_timer}")])
            eff_skip = [w for w in eff_skip
                        if w not in (int(block_start_word), int(timer_start_word))]
        elif (timer_start_word is not None and kit.r_stamp is None
              and kit.r_timer is not None and kit.r_exit_clock is not None
              and kit.ur_clk is not None  # a kit short of URs keeps its exit clock in an R only
              and not has_smem_copy and drain is None and plan.arch in UR_BASE_STG_ARCHES
              and (entry_timer_reg is None or f"R{kit.r_timer}" != entry_timer_reg)):
            start_folded = True
            start_fold_case = "ur_clk"
            eff_extra.extend([(int(block_start_word) - META_WORDS, f"UR{kit.ur_clk}"),
                              (int(timer_start_word) - META_WORDS, f"R{kit.r_timer}")])
            eff_skip = [w for w in eff_skip
                        if w not in (int(block_start_word), int(timer_start_word))]
        elif timer_start_word is None:
            r_s = kit.r_stamp if kit.r_stamp is not None else kit.r_timer
            if r_s is not None:
                start_folded = True
                start_fold_case = "clk_only"
                start_fold_reg = r_s
                eff_extra.append((int(block_start_word) - META_WORDS, f"R{r_s}"))
                eff_skip = [w for w in eff_skip if w != int(block_start_word)]

    chosen_fp: Optional[_FastMultiPlan] = None
    inline_tail_words: tuple = ()
    early_exits = range(exit_word0, exit_word0 + n_exits) if stamp.early else ()
    if can_fast:
        meta_pre = meta_bank(kit, shard_points, eff_extra)
        skip_probe = eff_skip if exit_folded else [*eff_skip, *early_exits]
        if (block_end_word is not None and not has_smem_copy and drain is None
                and (timer_end_word is None
                     or (int(timer_end_word) == int(block_end_word) + 1
                         and (int(block_end_word) + kit.address_bias // 4) % 2 == 0))):
            inline_tail_words = ((int(block_end_word),) if timer_end_word is None
                                 else (int(block_end_word), int(timer_end_word)))
        chosen_fp, slow_rows = _slot_variants(
            kit, plan, shard_points, extra_words=eff_extra, skip_words=skip_probe,
            meta_pre=meta_pre, exit_yield=exit_yield, early_words=early_words,
            can_fast=True, filtered=bool(plan.warps), preserve_addr=preserve_addr,
            prefer_128=prefer_128, inline_tail_words=inline_tail_words,
            entry_timer_reg=entry_timer_reg)

    if chosen_fp is None:
        # Folding is valid only with the selected multi-lane layout. Restore
        # the original slot and stamp order for a one-lane block.
        meta_pre = None if plan.warps.counted else meta_bank(kit, shard_points, extra_words)
        slow_rows = _single_lane_slot_rows(
            kit, plan, *_slot_sources(shard_points, extra_words),
            skip_words=(*skip_words, *early_exits), exit_yield=exit_yield,
            meta_pre=meta_pre, early_words=early_words)
        exit_folded = False
        exit_sel_shadow = []
        exit_sel_post = []
        start_folded = False
        start_fold_case = None
        start_fold_reg = None

    spares = _start_spares(kit)
    if exit_folded and exit_sel_shadow:
        spares = tuple(r for r in spares if r != kit.r_exit_addr)
    elif stamp.early:
        spares = tuple(r for r in spares
                       if r != stamp.addr and not (stamp.by_word and r == kit.r_timer))

    setup = None
    # Deferring the address leaves the base pointer in r_addr and the warp
    # index in r_tmp until the branch. An unfolded stamp needs the final slot
    # address and can itself overwrite r_tmp before either path consumes it.
    # The ring's copy moves the slot address to uniform registers ahead of the
    # branch, so it needs the address finished there too.
    if (chosen_fp is not None and exit_folded and (start_folded or block_start_word is None)
            and not plan.warps and not has_smem_copy and drain is None and settle_ns == 0
            and _slot_r_ok(kit, plan, block, spares)):
        setup = _slot_setup(kit, chosen_fp, n_exits, start_fold_case)
    slot = _slot_with_meta(
        kit, plan, grid, block, meta_pre, spares, stamp, broadcast,
        exit_folded=exit_folded, exit_sel_shadow=exit_sel_shadow,
        setup=setup, post_interleave=exit_sel_post)
    rows = _exit_clock_rows(kit) + slot
    rank_reg = None
    if plan.warps.counted:
        if rank_word is None or block_end_word is None:
            raise KtimeError(
                "ktime_no_budget",
                "counted mode needs the tail rank word and the block's end "
                "stamp word (driver: rank_slot / block_slots)")
        rank_reg = kit.r_rank
        rows.append(_store_row(kit, 32, int(rank_word), rank_reg))

    if start_folded:
        if start_fold_case == "pair":
            rows += [_row(f"CS2R.32 R{kit.r_stamp}, SR_CLOCKLO"),
                     _row(f"CS2R.32 R{kit.r_timer}, {GLOBALTIMER_SR}")]
        elif start_fold_case == "ur_clk":
            start_ur_clk_tmp = setup.vote if setup is not None else kit.r_tmp
            rows += [_row(f"CS2R.32 R{start_ur_clk_tmp}, SR_CLOCKLO"),
                     _row(f"CS2R.32 R{kit.r_timer}, {GLOBALTIMER_SR}"),
                     _row(f"R2UR UR{kit.ur_clk}, R{start_ur_clk_tmp}")]
        elif start_fold_case == "clk_only" and start_fold_reg is not None:
            rows.append(_row(f"CS2R.32 R{start_fold_reg}, SR_CLOCKLO"))
        if stamp.early and not exit_folded and not stamp.by_word:
            rows += list(stamp.wide) + list(stamp.store)
    else:
        rows += _start_stamp_rows(kit, stamp, block_start_word, timer_start_word,
                                  arch=plan.arch, entry_timer_reg=entry_timer_reg,
                                  skip_exit_store=exit_folded)
    if drain is not None:
        # The last chunks go out before the slot stores, so the head words they store
        # are final.
        _ring_stores_waited(smem_ring, rows[0])
        rows += ring_drain_exit_rows(kit, smem_ring, plan.arch)
    elif has_smem_copy:
        # The lanes copy's prologue goes before the slot stores so its latencies hide
        # under the gathers.
        if copy_mode != "single":
            rows += ring_copy_prologue_rows(kit, smem_ring, fallback=(copy_mode == "lanes"),
                                            filtered=bool(plan.warps))
    rows += nanosleep_rows(settle_ns)
    has_inline_tail = chosen_fp is not None and chosen_fp.inline_tail_lane not in (None, 0)
    if chosen_fp is None:
        slot_rows = slow_rows
    else:
        tail_direct_timer = (
            start_folded
            or (plan.arch in UR_BASE_STG_ARCHES and not stamp.by_word
                and kit.r_timer is not None and kit.r_timer != kit.r_tmp
                and (entry_timer_reg is None or f"R{kit.r_timer}" != entry_timer_reg))
        )
        fast = _emit_fast_multi(
            kit, plan, chosen_fp, exit_yield=exit_yield, filtered=bool(plan.warps),
            preserve_addr=preserve_addr, setup=setup,
            block_end_word=block_end_word, timer_end_word=timer_end_word,
            tail_direct_timer=tail_direct_timer)
        lead = ([_row(f"IMAD.WIDE.U32 R{kit.r_addr}, R{kit.r_tmp}, "
                      f"{hex(plan.words_per_warp * 4)}, R{kit.r_addr}")]
                if setup is not None else ())
        slot_rows = _slot_branches(fast, slow_rows, lead)
    used_256 = any(".256 " in row["sass"] for row in slot_rows)
    if kit.mem_desc is None and used_256 and (setup is None or setup.desc_bank is None):
        # The base pair is free once the address is in R: it becomes the memory descriptor.
        rows.append(_row(f"LDCU.64 UR{kit.ur_base}, c[0x0][{hex(kit.desc_bank)}]"))
    ur_dst_ready = ring_copy_ur_dst_ready(kit, plan.arch, counted=plan.warps.counted,
                                          used_256=used_256)
    if (smem_ring is not None and not smem_ring.is_global and drain is None
            and ur_dst_ready and any("LDC.64 " in row["sass"] for row in slot)):
        # Hoist the 13-cycle R2UR before slot_rows so it hides completely under the gathers.
        rows += [_row(f"R2UR UR{kit.ur_base}, R{kit.r_addr}"),
                 _row(f"R2UR UR{kit.ur_base + 1}, R{kit.r_addr + 1}")]
    rows += slot_rows
    if smem_ring is not None and smem_ring.is_global:
        _ring_stores_waited(smem_ring, rows[0])
        copy = []
    elif smem_ring is not None and drain is None:
        copy = _ring_copy_rows(kit, smem_ring, copy_mode, rows[0], ur_dst_ready=ur_dst_ready,
                               arch=plan.arch)
    else:
        copy = []
    tail = _block_tail_rows(kit, stamp, n_exits, block_end_word, timer_end_word,
                            rank_word, rank_reg, arch=plan.arch,
                            entry_timer_reg=entry_timer_reg,
                            exit_folded=exit_folded)
    if any(f"`({RING_COPY_DONE_LABEL})" in r["sass"] for r in copy):
        if not tail:
            raise KtimeError("ktime_sched_verify",
                             "the ring copy's fallback needs a row after the "
                             "copy to land on (driver bug)")
        tail[0]["label"] = RING_COPY_DONE_LABEL
    if any(f"`({SLOT_DONE_LABEL})" in r["sass"] for r in slot_rows):
        if has_inline_tail:
            # Fast path already ran inline same-lane tail; slow path runs external tail then lands here.
            rows += copy
            rows += tail
            done_nop = _row("NOP")
            done_nop["label"] = SLOT_DONE_LABEL
            rows.append(done_nop)
        else:
            after = copy if copy else tail
            if after:
                existing = after[0].get("label")
                if existing:
                    old_tok, new_tok = f"`({SLOT_DONE_LABEL})", f"`({existing})"
                    for r in slot_rows:
                        if old_tok in r["sass"]:
                            r["sass"] = r["sass"].replace(old_tok, new_tok)
                        if "ledger" in r and old_tok in r["ledger"]:
                            r["ledger"] = r["ledger"].replace(old_tok, new_tok)
                else:
                    after[0]["label"] = SLOT_DONE_LABEL
            else:
                done_nop = _row("NOP")
                done_nop["label"] = SLOT_DONE_LABEL
                rows.append(done_nop)
            rows += copy
            rows += tail
    else:
        rows += copy
        rows += tail
    for r in rows:
        if r["control"] is None:
            r["attrs"] = EXIT_YIELD_ATTR[exit_yield]
    return rows


def ring_copy_ur_dst_ready(kit: EpilogueKit, arch: str, *, counted: bool,
                           used_256: bool) -> bool:
    """Whether the ring's exit copy stores through ``[R.U32+UR_base]`` (``ur_dst_ready``): on
    ``UR_BASE_STG_ARCHES``, with an uncounted filter, no memory descriptor and no 256-bit slot
    store. One answer for ``build_exit_block`` and the plan preview's ``exit_rows``."""
    return (arch in UR_BASE_STG_ARCHES and not counted and kit.mem_desc is None
            and not used_256)


def _need_param_slot(plan: KtimePlan) -> None:
    if plan.param_slot is None:
        raise KtimeError("ktime_param_append_unsupported", "the ktime buffer parameter was not "
                         "appended; run cuda-edit param-append first")


def _check_block_inputs(kit: EpilogueKit, plan: KtimePlan, exit_yield: str) -> None:
    _need_block_kit(kit)
    if exit_yield not in EXIT_YIELD_MODES:
        raise KtimeError(
            "ktime_sched_verify",
            f"unknown exit_yield {exit_yield!r}: use "
            f"{' or '.join(map(repr, EXIT_YIELD_MODES))}")
    _need_param_slot(plan)
    if plan.words_per_warp % SLOT_ALIGN_WORDS:
        raise KtimeError(
            "ktime_sched_verify",
            f"words_per_warp {plan.words_per_warp} is not a multiple of "
            f"{SLOT_ALIGN_WORDS}: the wide-store slot is unaligned (driver "
            f"bug)")


@dataclass
class _ExitStamp:
    """How the fired exit's clock reaches its word.

    ``early``: stored right after the block-start stamp, freeing its registers; it needs its
    own clock register and, with several EXITs, an address pair or ``by_word``. Otherwise it is
    the last store but the end stamp. ``by_word``: one predicated store per EXIT word, the id
    compared in the timer register before the timer lands there (no address pair needed)."""
    clock: int  # the R the exit clock is read into
    addr: int  # the address pair the stamp is stored through
    early: bool
    by_word: bool
    mov: list  # the exit id into an R
    wide: list  # the stamp's address from the id
    store: list


def _exit_stamp(kit: EpilogueKit, exit_word0: int, n_exits: int,
                timer_start_word: Optional[int]) -> _ExitStamp:
    rt, a, e, pk = kit.r_tmp, kit.r_addr, kit.ur_exit, kit.p
    clock = kit.r_exit_clock if kit.r_exit_clock is not None else rt
    addr = kit.r_exit_addr if kit.r_exit_addr is not None else a
    timer_own = timer_start_word is None or (
        kit.r_timer is not None and kit.r_timer not in (addr, addr + 1, rt, clock))
    by_word = (kit.r_exit_clock is not None and n_exits != 1
               and kit.r_exit_addr is None and kit.p2 is not None
               and n_exits <= EXIT_WORDS_BY_PREDICATE
               and timer_start_word is not None and kit.r_timer is not None
               and kit.r_timer not in (rt, clock))
    early = by_word or (kit.r_exit_clock is not None
                        and (n_exits == 1 or kit.r_exit_addr is not None) and timer_own)
    if by_word:
        store = []
        for k in range(n_exits):
            asm_addr, dis_addr = _st_addr(kit, a, 4 * (exit_word0 + k) + kit.address_bias)
            store += [_row(f"ISETP.EQ.U32.AND P{kit.p2}, PT, R{kit.r_timer}, {hex(k + 1)}, P{pk}"),
                      _row(f"@P{kit.p2} {_stg(kit)} {asm_addr}, R{clock}",
                           ledger=f"@P{kit.p2} {_stg(kit)} {dis_addr}, R{clock}")]
        return _ExitStamp(clock, addr, early, by_word, [_row(f"MOV R{kit.r_timer}, UR{e}")], [],
                          store)
    mov, wide = [], []
    if n_exits != 1:
        # URe holds the fired exit's 1-based id; the word offset rides the immediate.
        mv = addr if addr != a else rt
        mov = [_row(f"MOV R{mv}, UR{e}")]
        wide = [_row(f"IMAD.WIDE.U32 R{addr}, R{mv}, 0x4, R{a}")]
    asm_addr, dis_addr = _st_addr(
        kit, a if n_exits == 1 else addr,
        4 * (exit_word0 if n_exits == 1 else exit_word0 - 1) + kit.address_bias)
    store = [_row(f"@P{pk} {_stg(kit)} {asm_addr}, R{clock}",
                  ledger=f"@P{pk} {_stg(kit)} {dis_addr}, R{clock}")]
    return _ExitStamp(clock, addr, early, by_word, mov, wide, store)


def _exit_clock_rows(kit: EpilogueKit) -> list[dict]:
    """The exit stamp, pinned to be the block's first issue; with a courier, at the R2UR feed
    floor."""
    own = kit.r_exit_clock is not None
    rows = [_row(f"CS2R.32 R{kit.r_exit_clock if own else kit.r_tmp}, SR_CLOCKLO",
                 {"stall": 1 if own else EXIT_STAMP_STALL, "yield": 0, "wr_barrier": 7,
                  "rd_barrier": 7, "wait_mask": kit.exit_clock_wait})]
    if not own:
        rows.append(_row(f"R2UR UR{kit.ur_clk}, R{kit.r_tmp}"))
    return rows


def _slot_with_meta(kit: EpilogueKit, plan: KtimePlan, grid, block, mb, spares,
                    stamp: _ExitStamp, broadcast: bool, *,
                    exit_folded: bool = False,
                    exit_sel_shadow: Sequence[dict] = (),
                    setup: Optional[_SlotSetup] = None,
                    post_interleave: Sequence[dict] = ()) -> list[dict]:
    """Fill the selected meta bank during slot math while the address is pending."""
    shadow = (list(exit_sel_shadow) if exit_folded
              else list(stamp.mov if stamp.early else ()))
    meta3 = None
    if mb is not None:
        m = mb[0]
        meta_movs = [_gather_row(gather_move(m + 1, f"UR{kit.ur_exit}", 0)),
                     _gather_row(gather_move(m + 2, hex(FLAG_SENTINEL_ZERO), 1))]
        if exit_folded and len(shadow) >= 3:
            # Interleave meta moves between MOV R{ea}, UR{exit} and ISETP.EQ P1/P2 (hides 4-cy RAW).
            shadow = [shadow[0]] + meta_movs + shadow[1:]
        else:
            shadow += meta_movs
        if setup is None:
            shadow[0:0] = [_gather_row(f"S2R R{m}, SR_VIRTUALSMID")]
        meta3 = m + 3
    slot = block_slot_rows(kit, plan, grid, block,
                           slot_bcast_reg=kit.r_spare[2] if broadcast else None,
                           elect=True, spare_r=spares, shadow=shadow, meta3_r=meta3,
                           setup=setup, post_interleave=post_interleave)
    if meta3 is not None and not any(r["sass"].split(" ", 2)[1:2] == [f"R{meta3},"]
                                     for r in slot):
        raise KtimeError("ktime_sched_verify",
                         "the slot math did not gather the warp index into "
                         "the meta bank (emitter bug)")
    return slot


def _start_stamp_rows(kit: EpilogueKit, stamp: _ExitStamp, block_start_word: Optional[int],
                      timer_start_word: Optional[int], *,
                      arch: Optional[str] = None,
                      entry_timer_reg: Optional[str] = None,
                      skip_exit_store: bool = False) -> list[dict]:
    """The early exit stamp's address, the block-start stamp after the slot math and before any
    store (the gather skips its words), and the early exit stamp's store."""
    rows = list(stamp.wide) if (stamp.early and not skip_exit_store) else []
    if block_start_word is not None:
        pair = _stamp_pair_rows(kit, kit.r_tmp, kit.ur_one, block_start_word, timer_start_word,
                                arch=arch, delay_timer_r=(stamp.by_word and not skip_exit_store),
                                entry_timer_reg=entry_timer_reg)
        if stamp.by_word and not skip_exit_store:
            k = next(i for i, r in enumerate(pair)
                     if r["sass"].startswith(f"MOV R{kit.r_timer}, UR"))
            pair[k:k] = stamp.store
        rows += pair
    if stamp.early and not stamp.by_word and not skip_exit_store:
        rows += stamp.store
    return rows


def _ring_copy_rows(kit: EpilogueKit, sr: SmemRingPlan, copy_mode: str,
                    exit_clock: dict, *, ur_dst_ready: bool = False,
                    arch: Optional[str] = None) -> list[dict]:
    """The ring's copy into the record."""
    _ring_stores_waited(sr, exit_clock)
    return _ring_copy_body(kit, sr, copy_mode, ur_dst_ready=ur_dst_ready, arch=arch)


def _ring_stores_waited(sr: SmemRingPlan, exit_clock: dict) -> None:
    """The exit stamp waits on the ring's scoreboard(s) so every STS/STG has retired its
    operands before a copy reads the ring or global readback reads stale buffers; with
    batch-local registers every tail drained its own store, so no wait."""
    if not sr.local_regs:
        mask = 1 << sr.sb
        if sr.sb2 is not None:
            mask |= 1 << sr.sb2
        exit_clock["control"]["wait_mask"] |= mask


def ring_drain_exit_rows(kit: EpilogueKit, sr: SmemRingPlan, arch: str) -> list[dict]:
    """The drained ring's exit copy (``ringdrain_rows.exit_rows``), after the slot math,
    whose elected lane ``kit.p`` raises the rows used. The pool take borrows the lanes copy's
    spare pair, its first spare single and P2, all dead at every EXIT and never an R home."""
    # ringdrain_rows imports this module, and the driver package imports both.
    from . import ringdrain_rows
    from .driver.ringdrain import DrainSite
    if len(kit.r_spare) < 4 or kit.p2 is None:
        raise KtimeError(
            "ktime_ring_budget",
            f"the drained ring's exit copy takes a pool slot with an even register pair, one "
            f"more R and a second P, all free at every EXIT beside the exit block's own, and "
            f"this kernel leaves {len(kit.r_spare)} of the 4 spare R"
            f"{'' if kit.p2 is not None else ' and no second P'}; ring_drain: false (or "
            f"KTIME_RING_DRAIN unset) copies the ring at EXIT with the elected lane instead")
    dp = sr.drain
    site = DrainSite(pair=int(kit.r_spare[3]), r=int(kit.r_spare[0]), p=int(kit.p2))
    return ringdrain_rows.exit_rows(sr, dp, arch=arch, site=site, one_lane=kit.p,
                                    fixed_param=dp.fixed_param, pool_param=dp.pool_param,
                                    desc_param=dp.desc_param)


def _ring_copy_body(kit: EpilogueKit, sr: SmemRingPlan, copy_mode: str, *,
                    ur_dst_ready: bool = False, arch: Optional[str] = None) -> list[dict]:
    """The copy after its prologue: the elected lane alone, every lane with the elected lane
    as the fallback, or every lane and then the elected lane's copy of the shadow words."""
    if copy_mode == "single":
        return ring_copy_single_rows(kit, sr, sr.start, ur_dst_ready=ur_dst_ready, arch=arch)
    if copy_mode == "control":
        return (ring_copy_loop_rows(kit, sr, fallback=False)
                + ring_copy_single_rows(kit, sr, sr.shadow_start))
    return ring_copy_loop_rows(kit, sr, fallback=True, ur_dst_ready=ur_dst_ready, arch=arch)


def _block_tail_rows(kit: EpilogueKit, stamp: _ExitStamp, n_exits: int,
                     block_end_word: Optional[int], timer_end_word: Optional[int],
                     rank_word: Optional[int], rank_reg: Optional[int], *,
                     arch: Optional[str] = None,
                     entry_timer_reg: Optional[str] = None,
                     exit_folded: bool = False) -> list[dict]:
    """The late exit stamp (it lands on top of the zero its group wrote, in program order), the
    block-end stamp and timer, and the counted mode's tail rank."""
    rt, a = kit.r_tmp, kit.r_addr
    tail = []
    if not stamp.early and not exit_folded:
        tail += stamp.mov + stamp.wide
        if kit.r_exit_clock is None:
            tail.append(_row(f"MOV R{rt}, UR{kit.ur_clk}"))
        tail += stamp.store
    if block_end_word is None:
        return tail
    if not stamp.early and not exit_folded and n_exits != 1 and stamp.addr == a:
        tail.append(_row(f"MOV R{rt}, UR{kit.ur_exit}"))
        tail.append(_row(f"IMAD.WIDE R{a}, R{rt}, -0x4, R{a}"))
    pair_override = None
    if (kit.r_stamp is None and timer_end_word is not None and arch in UR_BASE_STG_ARCHES
            and not stamp.by_word and kit.r_timer is not None and kit.store_bits >= 64
            and int(timer_end_word) == int(block_end_word) + 1
            and (int(block_end_word) + kit.address_bias // 4) % 2 == 0):
        pair_override = _tail_bank_pair(kit, entry_timer_reg=entry_timer_reg)
    # A by_word exit's start pair must read its timer through S2UR + MOV, because its exit-word
    # stores compare the exit id in R_timer before the timer lands there (_start_stamp_rows).
    # The end pair takes the same path, not a direct CS2R.32, so the block's two timer reads
    # stay alike. It costs a few rows; the by_word stores are done by now.
    tail += _stamp_pair_rows(kit, rt, kit.ur_one, block_end_word, timer_end_word,
                             delay_timer_r=(stamp.by_word and not exit_folded), arch=arch,
                             entry_timer_reg=entry_timer_reg, pair_override=pair_override)
    if rank_reg is not None:
        tail.append(_store_row(kit, 32, int(rank_word) + 1, rank_reg))
    return tail


def _start_spares(kit: EpilogueKit) -> tuple:
    """R registers the slot math may use as scratch before the first store."""
    ea = kit.r_exit_addr
    out = ([ea, ea + 1] if ea is not None else []) + [kit.r_timer, kit.r_stamp]
    return tuple(r for r in dict.fromkeys(out) if r is not None
                 and r not in (kit.r_tmp, kit.r_exit_clock, kit.r_addr, kit.r_addr + 1))


# "immediate": every firing of a loop point goes to its own ring in the warp slot,
# through USTGR. A USTGR reads its URs late, so each ring store arms ``ring.sb`` and the
# next firing waits on it; the uniform add feeding its address needs 8 cycles, so the
# address rows stay SCHED. Where the arch has no USTGR the firing's STG stores arm
# ``ring.sb`` and its own closing NOP waits on it (THE STG STORE, ``ring_store_rows``).


def ring_address_rows(ring: RingPlan, g_u: str = "") -> list[dict]:
    """SCHED rows: ``addr = base + (iter & (entries - 1)) * stride``. Under THE MASK IN THE
    ADDRESS ``ur_mask`` is ``ur_addr``: the UIMAD.WIDE.U32 reads the slot from the pair's low
    half and overwrites the pair, a form ptxas emits itself (``UIMAD.WIDE.U32 UR8, UR8, 0x2,
    UR4``). The previous firing's USTGR read that pair late, and it has read it by this
    firing's ULOP3.LUT: the capture's CS2R waits on the ring's own scoreboard first, or on a
    shared index the kernel's wait drains before the courier's R2UR (``RingPlan.capture_wait``,
    loopmodes._ring_window). Under THE STG STORE no capture waits: the previous firing's own
    NOP waited until its stores had read their copies of the pair (``ring_store_rows``).

    THE BORROWED RING: ``ur_base`` is the warp's slot base, so the ring's own place in the
    record has to enter here. An STG takes any offset, so there the store carries it
    (``ring_store_rows``). USTGR's immediate reaches 8 words only (``word_imm``), so one more
    row adds the ring's first entry to the slot before the multiply; the ring starts on a whole
    entry (``borrowed_ring_start``)."""
    stride = 4 * ring.words_per_entry
    mask = _row(f"{g_u}ULOP3.LUT UR{ring.ur_mask}, UR{ring.ur_iter}, "
                f"{hex(ring.entries - 1)}, URZ, 0xc0, !UPT")
    address = _row(f"{g_u}UIMAD.WIDE.U32 UR{ring.ur_addr}, UR{ring.ur_mask}, "
                   f"{hex(stride)}, UR{ring.ur_base}")
    if not ring.borrowed or ring.stg:
        return [mask, address]
    first, odd = divmod(META_WORDS + ring.start, ring.words_per_entry)
    if odd:
        raise KtimeError("ktime_edit_fault",
                         f"a borrowed ring of {ring.words_per_entry}-word entries starts at "
                         f"record word {META_WORDS + ring.start} (planner bug: it starts on a "
                         "whole entry)")
    return [mask,
            _row(f"{g_u}UIADD3 UR{ring.ur_mask}, UPT, UPT, UR{ring.ur_mask}, {hex(first)}, URZ"),
            address]


def borrowed_ring_start(words: int, words_per_entry: int) -> int:
    """The first clock word a borrowed USTGR ring of ``words_per_entry``-word entries may start
    at, at or after ``words``: one whose record word is a whole number of entries, since the
    firing reaches the ring by adding entries to its slot (``ring_address_rows``)."""
    return words + (-(META_WORDS + words)) % words_per_entry


_UR = re.compile(r"UR\d+")


def ring_store_rows(ring: RingPlan, srcs: Sequence[str]) -> list[dict]:
    """The firing's words out, word k from the uniform register ``srcs[k]`` (one for a single
    stamp; pre, then post for a pair).

    With USTGR, one row a word: the ring's state must stay free from entry to every EXIT, and
    the UR file has that room. THE STG STORE, where the arch has no
    USTGR: the address pair and each word are copied into the point's store registers, an
    ``STG.E`` a word reads them on the ring's scoreboard, and a NOP waits for those reads
    before any row can write the registers again. No lane is elected and no row is guarded:
    every operand of the store is a copy of a uniform register, so every lane that runs it
    writes the same word to the same address, as the direct capture's stores do. A
    source that is no uniform register is refused here, never stored.

    THE BORROWED RING: the address pair and the stamps are only dead at these rows, and a
    USTGR reads them late, so its firing ends with the same NOP. Its STG reaches the ring from
    the warp's slot base by the store's own offset."""
    if not all(_UR.fullmatch(src) for src in srcs):
        raise KtimeError("ktime_edit_fault",
                         f"a ring store of {', '.join(srcs)} "
                         "(planner bug: a ring stores uniform registers only)")
    if not ring.stg:
        rows = [_row(f"{USTGR} [UR{ring.ur_addr}{_imm(word_imm(k))}], {src}",
                     ustgr_ctrl(ring.sb)) for k, src in enumerate(srcs)]
        return rows + ([_row("NOP", wait_ctrl(ring.sb))] if ring.borrowed else [])
    place = 4 * (META_WORDS + ring.start) if ring.borrowed else 0
    a, data = ring.r_addr, ring.r_data[:len(srcs)]
    if a % 2 or len(data) < len(srcs) or len({a, a + 1, *data}) < 2 + len(srcs):
        raise KtimeError("ktime_edit_fault",
                         f"a ring store of {len(srcs)} word(s) holds the address pair R{a}, "
                         f"R{a + 1} and the word register(s) {list(data)} (planner bug: the STG "
                         "store takes an even pair and one other register a word)")
    rows = [_row(f"MOV R{a}, UR{ring.ur_addr}"), _row(f"MOV R{a + 1}, UR{ring.ur_addr + 1}")]
    rows += [_row(f"MOV R{d}, {src}") for d, src in zip(data, srcs)]
    for k, d in enumerate(data):
        asm_addr, dis_addr = _r_addr(a, place + 4 * k)
        # the USTGR row's control word, and the wait that SASS trace's uniform stores end with
        rows.append(_row(f"STG.E {asm_addr}, R{d}", ustgr_ctrl(ring.sb),
                         ledger=f"STG.E {dis_addr}, R{d}"))
    return rows + [_row("NOP", wait_ctrl(ring.sb))]


def ring_bump_row(ring: RingPlan, g_u: str = "") -> dict:
    """Count this firing (SCHED: nothing reads the counter until the next firing)."""
    # The canonical spelling: nvdisasm reads the short form back as a different instruction.
    return _row(f"{g_u}UIADD3 UR{ring.ur_iter}, UPT, UPT, "
                f"UR{ring.ur_iter}, 0x1, URZ")


def ring_entry_rows(kit: EpilogueKit, plan: KtimePlan, grid, block,
                    rings: Sequence[RingPlan]) -> list[dict]:
    """Entry setup for every ring of one shard: the slot math once, then a base and a zeroed
    counter per ring. Pinned on the ring's own scoreboard, because a SCHED row there could give
    user rows new waits. A borrowed ring has no base of its own: its firings start from the slot
    base the math leaves in the kit's pair."""
    _need_param_slot(plan)
    # THE STG STORE: an STG takes any offset, so its base carries no lead (ring_store_rows).
    rows = slot_math_rows(kit, plan, grid, block, plan.param_slot,
                          pin_wr=rings[0].sb if rings else None,
                          lead=0 if rings and rings[0].stg else BASE_LEAD)
    for ring in rings:
        if ring.borrowed:
            if ring.ur_base != kit.ur_base:
                raise KtimeError("ktime_edit_fault",
                                 f"a borrowed ring's base is UR{ring.ur_base}, and the slot "
                                 f"base is in UR{kit.ur_base} (planner bug)")
            rows.append(_row(f"UMOV UR{ring.ur_iter}, URZ", alu_ctrl()))
            continue
        rows.append(_row(
            f"UIMAD.WIDE.U32 UR{ring.ur_base}, UR{kit.ur_one}, "
            f"{hex(4 * (META_WORDS + ring.start))}, UR{kit.ur_base}",
            alu_ctrl(UALU_WIDE_STALL)))
        rows.append(_row(f"UMOV UR{ring.ur_iter}, URZ", alu_ctrl()))
    return rows


# "ring": a per-warp shared-memory ring. Per batch, a head after the first
# capture and a tail of STS rows after the last, all pinned at the scheduler's own floors
# (model.STS_*) so the identity gate sees no re-derived user wait.

def smem_ring_pipelined(sr: SmemRingPlan) -> bool:
    """True when the ring updates its cursor after stores and avoids UR_a RAW stalls in the head."""
    return sr.drain is None and not sr.bump_first


def _global_warp_index_rows(sr: SmemRingPlan, arch, grid, block, warps, warp_slots: int) -> list[dict]:
    """Pinned entry rows leaving compact global-ring slot index in ``UR{sr.ur_w}`` (excluded
    warps routed to ``warp_slots``)."""
    sb = sr.sb
    bx, by, bz = (tuple(int(v) for v in (sr.block_dims or block or (32, 1, 1))) + (1, 1, 1))[:3]
    gx, gy, gz = (tuple(int(v) for v in (grid or (1, 1, 1))) + (1, 1, 1))[:3]
    wpb = (bx * by * bz + 31) // 32
    rt, w, t = sr.r_setup, sr.ur_w, sr.ur_t
    ctrl = {"s2r": lambda: src_ctrl(sb),
            "r2ur": lambda: pinned_ctrl(ur_move_to_ualu_stall(arch), yld=0, wait=1 << sb),
            "ualu": lambda: pinned_ctrl(UALU_RAW_STALL)}
    tid = linear_tid_ops(rt, w, t, (bx, by, bz))
    in_cta = warps.warp_in_cta if warps is not None else None
    wpb_scale = 1 if in_cta is not None else wpb
    rows = [_row(text, ctrl[kind]()) for kind, text in tid]
    up = sr.entry_up
    p_in = None
    if in_cta is not None:
        assert up is not None
        rows.append(_row(f"UISETP.EQ.U32.AND UP{up}, UPT, UR{w}, {hex(in_cta)}, UPT",
                         pinned_ctrl(1)))
        rows.append(_row(f"UMOV UR{w}, URZ", pinned_ctrl(UALU_RAW_STALL)))
        p_in = up
    # Compute global index into UR{w}: ur_t is free scratch, ur_p is free before zeroing.
    cta_axes = [("X", wpb_scale)] + ([("Y", gx * wpb_scale)] if gy > 1 or gz > 1 else [])
    if gz > 1:
        cta_axes.append(("Z", gx * gy * wpb_scale))
    if gx * gy * gz > 1:
        for axis, scale in cta_axes:
            rows.append(_row(f"S2UR UR{t}, SR_CTAID.{axis}", src_ctrl(sb)))
            rows.append(_row(f"UIMAD UR{w}, UR{t}, {hex(scale)}, UR{w}",
                             pinned_ctrl(UALU_RAW_STALL, yld=0, wait=1 << sb)))
    # Narrow static warp filters (ctas / tail_ctas / ranges / warp_in_cta) to discard slot.
    if sr.discard_ring and warps is not None:
        assert up is not None
        step_w = 1 if in_cta is not None else wpb
        if warps.tail_ctas is not None:
            (_lo, hi), (tlo, _thi) = warps.ctas, warps.tail_ctas
            head_w, tail_w = (hi + 1) * step_w, tlo * step_w
            gap = tail_w - head_w
            rows += [
                _row(f"UIADD3 UR{t}, UPT, UPT, UR{w}, -{hex(head_w)}, URZ", pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UISETP.GE.U32.AND UP{up}, UPT, UR{t}, {hex(gap)}, {'UP' + str(p_in) if p_in is not None else 'UPT'}",
                     pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UIADD3 UR{t}, UPT, UPT, UR{t}, -{hex(gap)}, URZ", pinned_ctrl(UALU_RAW_STALL)),
                _row(f"USHF.R.U32.HI UR{t}, URZ, 0x1f, UR{t}", pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UIMAD UR{w}, UR{t}, {hex(gap)}, UR{w}", pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UIADD3 UR{w}, UPT, UPT, UR{w}, -{hex(gap)}, URZ", pinned_ctrl(UALU_RAW_STALL)),
            ]
        elif warps.ctas is not None:
            lo, hi = warps.ctas
            if lo:
                rows.append(_row(f"UIADD3 UR{w}, UPT, UPT, UR{w}, -{hex(lo * step_w)}, URZ",
                                 pinned_ctrl(UALU_RAW_STALL)))
            rows.append(_row(
                f"UISETP.LT.U32.AND UP{up}, UPT, UR{w}, {hex((hi - lo + 1) * step_w)}, "
                f"{'UP' + str(p_in) if p_in is not None else 'UPT'}",
                pinned_ctrl(UALU_RAW_STALL)))
        elif warps.ranges:
            from .direct import _slot_chain
            segs = warps.segments(step_w)
            for s in _slot_chain(f"UR{w}", f"UR{t}", segs, gx * gy * gz * step_w,
                                 uniform=True, pred=f"UP{up}")[:-1]:
                rows.append(_row(s, pinned_ctrl(UALU_RAW_STALL)))
            rows += [
                _row(f"UIADD3 UR{w}, UPT, UPT, UR{w}, -UR{t}, URZ", pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UISETP.LT.U32.AND UP{up}, UPT, UR{w}, {hex(sum(c for _f, c in segs))}, "
                     f"{'UP' + str(p_in) if p_in is not None else 'UPT'}",
                     pinned_ctrl(UALU_RAW_STALL)),
            ]
        # The USEL reads the UMOV's result, so the UMOV keeps the uniform RAW stall: a shorter one
        # leaves the last CTAID in UR{t}, and an excluded warp writes a captured warp's ring.
        rows += [
            _row(f"UMOV UR{t}, {hex(warp_slots)}", pinned_ctrl(UALU_RAW_STALL)),
            _row(f"USEL UR{w}, UR{w}, UR{t}, UP{up}", pinned_ctrl(UALU_RAW_STALL)),
        ]
    return rows


# loops="early" keeps the first slots - 1 batches and overwrites the last slot. Its cursor URa stops
# at the last slot by one of three clamps (driver/smemring.py picks the mode):
#   up      a free uniform predicate. Each head sets UP = (URp < bytes - step) and UP, from the
#           count before the batch's own bump, and the tail advances with @UP UIADD3. The head's
#           UISETP and the tail's guarded read are one batch apart, so the emitter holds them
#           PRED_GUARD_STALL cycles apart (emit_loops).
#   uvimnmx sm_120a shared memory: URa = min(URa + step, URt), URt the last slot's address.
#   ushf    no free predicate: URt is the advance flag (1 or 0). URp starts at -bytes and each tail
#           adds URt * step to it, so it stops at 0 after `slots` batches and never wraps; URt =
#           URp's sign bit, and URa += URt * step. The count saturates, so a ring that filled
#           tells only that slots or more batches ran (report_stats.decode_smem_ring).
def _early_count_init(sr: SmemRingPlan) -> str:
    """URp's first value for an early ring: -bytes in ``ushf`` mode, else 0."""
    return hex((-sr.bytes) & 0xffffffff) if sr.early_mode == "ushf" else "URZ"


def _early_entry_rows(sr: SmemRingPlan) -> list[dict]:
    """An early ring's clamp state, set at entry after URa and URp."""
    from .ringdrain_rows import PRED_GUARD_STALL
    if sr.early_mode == "up":
        # The first head's UISETP reads UP, and its tail's @UP may come right after it.
        rhs = hex(1) if sr.slots >= 2 else "URZ"
        return [_row(f"UISETP.NE.U32.AND UP{sr.up_clamp}, UPT, URZ, {rhs}, UPT",
                     pinned_ctrl(PRED_GUARD_STALL))]
    if sr.early_mode == "uvimnmx":
        step = 4 * sr.batch_words
        return [_row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{sr.ur_base}, {hex(sr.bytes - step)}, URZ",
                     pinned_ctrl(UALU_RAW_STALL))]
    # ushf: the first tail reads the flag.
    return [_row(f"UMOV UR{sr.ur_t}, 0x1", pinned_ctrl(UALU_RAW_STALL))]


def smem_ring_entry_rows(sr: SmemRingPlan, arch, *, grid=None, block=None,
                         param_slot: Optional[int] = None, warps=None,
                         warp_slots: int = 0) -> list[dict]:
    """Entry setup, pinned: supports both shared-memory and global-memory rings as well as
    pipelined ``early+recent`` and ``early`` policies."""
    sb = sr.sb
    pipelined = smem_ring_pipelined(sr)
    step = 4 * sr.batch_words
    rows = [_row(f"MOV R{r}, RZ", pinned_ctrl(1)) for r in sr.pad_zeros]

    if sr.is_global:
        if param_slot is None:
            raise KtimeError("ktime_param_append_unsupported",
                             "global ring requires param_slot in entry setup")
        # Issue LDCU.64 first so global pointer load overlaps warp index math.
        # Keep its control distinct from S2R's src_ctrl(sb) so _insert_grouped never merges ULDC/LDCU.
        rows.append(_row(f"LDCU.64 UR{sr.ur_a}, c[0x0][{hex(param_slot)}]",
                         pinned_ctrl(1, yld=0, wr=sb)))
        rows += _global_warp_index_rows(sr, arch, grid, block, warps, warp_slots)
        # Align ring0 to ring_bytes after records_end_bytes using ur_p as constant 1 scratch.
        align_add = sr.records_end_bytes + sr.bytes - 1
        align_mask = (~(sr.bytes - 1)) & 0xffffffff
        rows += [
            _row(f"UMOV UR{sr.ur_p}, 0x1", pinned_ctrl(UALU_RAW_STALL)),
            _row(f"UIMAD.WIDE.U32 UR{sr.ur_a}, UR{sr.ur_p}, {hex(align_add)}, UR{sr.ur_a}",
                 pinned_ctrl(UALU_WIDE_STALL, yld=0, wait=1 << sb)),
            _row(f"ULOP3.LUT UR{sr.ur_a}, UR{sr.ur_a}, {hex(align_mask)}, URZ, 0xc0, !UPT",
                 pinned_ctrl(UALU_WIDE_STALL)),
            # Its reader is the first store's address (early) or UMOV URt, URa; UIMAD.WIDE->UMOV
            # is 7 cycles on all four arches, and the UMOV chain finishes >= 12 before any STG.
            _row(f"UIMAD.WIDE.U32 UR{sr.ur_a}, UR{sr.ur_w}, {hex(sr.bytes)}, UR{sr.ur_a}",
                 pinned_ctrl(7)),
        ]
        if sr.is_early:
            rows.append(_row(f"UMOV UR{sr.ur_p}, {_early_count_init(sr)}", pinned_ctrl(1)))
            rows += _early_entry_rows(sr)
        else:
            # The first head's bump may be the next row, and it reads UR{ur_p}; UMOV->ULOP3 is <= 5.
            rows += [
                _row(f"UMOV UR{sr.ur_t}, UR{sr.ur_a}", pinned_ctrl(1)),
                _row(f"UMOV UR{sr.ur_p}, URZ", pinned_ctrl(UALU_RAW_STALL)),
            ]
        return rows

    ctrl = {"s2r": lambda: pinned_ctrl(SETUP_SRC_STALL, yld=0, wr=sb),  # >= 2 cycles before its wait
            "r2ur": lambda: pinned_ctrl(ur_move_to_ualu_stall(arch), yld=0, wait=1 << sb),
            "ualu": lambda: pinned_ctrl(UALU_RAW_STALL)}
    if sr.rank_base:
        rows.append(_row(f"S2UR UR{sr.ur_a}, SR_CgaCtaId", ctrl["s2r"]()))
    rows += [_row(text, ctrl[kind]())
             for kind, text in linear_tid_ops(sr.r_setup, sr.ur_w, sr.ur_t, sr.block_dims or (32, 1, 1))]
    if sr.select_warp is not None:
        w = sr.ur_w
        # w ^ k is 0..31, so (w ^ k + 31) >> 5 is 0 exactly when w == k.
        rows += [
            _row(f"ULOP3.LUT UR{w}, UR{w}, {hex(sr.select_warp)}, URZ, "
                 f"0x3c, !UPT", pinned_ctrl(UALU_RAW_STALL)),
            _row(f"UIADD3 UR{w}, UPT, UPT, UR{w}, 0x1f, URZ",
                 pinned_ctrl(UALU_RAW_STALL)),
            _row(f"USHF.R.U32.HI UR{w}, URZ, 0x5, UR{w}",
                 pinned_ctrl(UALU_RAW_STALL)),
        ]
    rows.append(_row(f"UMOV UR{sr.ur_t}, {hex(sr.ring0)}", pinned_ctrl(1)))
    if pipelined and sr.is_early:
        p_init = _early_count_init(sr)
    elif sr.bump_first:
        p_init = hex((-step) & 0xffffffff)
    else:
        p_init = None
    rows.append(_row(f"UMOV UR{sr.ur_p}, {p_init}", pinned_ctrl(1))
                if p_init is not None
                else _row(f"UMOV UR{sr.ur_p}, URZ", pinned_ctrl(1)))
    if sr.rank_base:
        rows.append(_row(f"ULEA UR{sr.ur_t}, UR{sr.ur_a}, UR{sr.ur_t}, 0x18",
                         pinned_ctrl(UALU_RAW_STALL, yld=0, wait=1 << sb)))
    # UIMAD -> UMOV requires 7 cycles, and UIMAD -> STS requires <= 9 cycles across all arches.
    has_umov_a = pipelined
    has_umov_t = bool(sr.prefix_slots) and not (pipelined and sr.is_early)
    has_umov = has_umov_a or has_umov_t
    rows.append(_row(f"UIMAD UR{sr.ur_base}, UR{sr.ur_w}, {hex(sr.bytes)}, "
                     f"UR{sr.ur_t}", pinned_ctrl(7 if has_umov else 9)))
    if pipelined:
        rows.append(_row(f"UMOV UR{sr.ur_a}, UR{sr.ur_base}",
                         pinned_ctrl(1 if has_umov_t else 2)))
        if sr.is_early:
            rows += _early_entry_rows(sr)
        elif sr.prefix_slots:
            rows.append(_row(f"UMOV UR{sr.ur_t}, UR{sr.ur_base}", pinned_ctrl(2)))
    elif sr.prefix_slots:
        rows.append(_row(f"UMOV UR{sr.ur_t}, UR{sr.ur_base}", pinned_ctrl(2)))
    total, off, zero = step, 0, []
    while off < total:
        size = 16 if total - off >= 16 else 8
        zero.append(f"STS.{8 * size} [UR{sr.ur_base}{_imm(off) if off else ''}], RZ")
        off += size
    last_st_stall = 3 if (len(zero) == 1 and has_umov_t) else 1
    return rows + [_row(t, pinned_ctrl(STS_B2B if k + 1 < len(zero) else last_st_stall, yld=0))
                   for k, t in enumerate(zero)]


def smem_ring_drain_rows(sr: SmemRingPlan,
                         sb: Optional[int] = None) -> list[dict]:
    """One pinned wait on the ring scoreboard(s) before a CALL or RET."""
    mask = 1 << (sr.sb if sb is None else sb)
    if sb is None and sr.sb2 is not None:
        mask |= 1 << sr.sb2
    return [_row("NOP", pinned_ctrl(1, yld=0, wait=mask))]


def smem_ring_latch_row(sr: SmemRingPlan) -> dict:
    """The INITIAL + RECENT latch: URt |= URp & H, where H is half the ring, so the
    suffix wraps once URp has reached H and the prefix keeps its first batches."""
    prefix = sr.prefix_slots * 4 * sr.batch_words
    return _row(f"ULOP3.LUT UR{sr.ur_t}, UR{sr.ur_p}, {hex(prefix)}, UR{sr.ur_t}, 0xea, !UPT",
                pinned_ctrl(UALU_TAIL_STALL))


def smem_ring_head_in_tail(sr: SmemRingPlan, b: RingBatch) -> bool:
    """When True, a pipelined packed batch hides its 1-row head uniform op inside its
    post-capture CS2R -> IADD3 shadow instead of emitting a separate head row.

    Excluded when ``sr.local_regs`` is set so ``emit_smem_ring_local_drains`` still has a
    non-clock head row to absorb the previous batch's store-read wait, and when ``sr.drain`` is
    active because ``drain_head_rows`` expects the bump row in the head.
    """
    return bool(smem_ring_pipelined(sr) and b.packed and not sr.local_regs and sr.drain is None
                and (not sr.is_early or sr.early_mode == "up"))


def smem_ring_head_rows(sr: SmemRingPlan, b: RingBatch) -> list[dict]:
    """The batch's address, tag and byte count near the store. In pipelined mode
    (``smem_ring_pipelined(sr)``), ``URa`` already points at the current batch slot so the head
    only sets the tag (if unpacked) and bumps ``URp``; an early ring's count moves into the
    tail, and its ``up`` clamp tests ``URp`` here (or in the tail when ``head_in_tail``)."""
    prefix = sr.prefix_slots * 4 * sr.batch_words
    if prefix:
        assert prefix * 2 == sr.bytes
    step = 4 * sr.batch_words
    tag = [] if b.packed else [_row(f"MOV R{b.regs[0]}, {hex(b.tag)}", pinned_ctrl(1))]
    if smem_ring_head_in_tail(sr, b):
        return []
    if smem_ring_pipelined(sr):
        if sr.is_early:
            if sr.early_mode == "up":
                # Advance after this batch while it is not the last slot's (see _early_count_init).
                test = _row(f"UISETP.LT.U32.AND UP{sr.up_clamp}, UPT, UR{sr.ur_p}, "
                            f"{hex(sr.bytes - step)}, UP{sr.up_clamp}", pinned_ctrl(1))
                return [test, *tag]
            return tag
        bump = _row(f"UIADD3 UR{sr.ur_p}, UPT, UPT, UR{sr.ur_p}, {hex(step)}, URZ",
                    pinned_ctrl(1))
        return [bump, *tag]
    bump = _row(f"UIADD3 UR{sr.ur_p}, UPT, UPT, UR{sr.ur_p}, {hex(step)}, URZ",
                pinned_ctrl(1))
    if not sr.bump_first:
        address = _row(f"ULOP3.LUT UR{sr.ur_a}, UR{sr.ur_p}, "
                       f"{hex(prefix - 1 if prefix else sr.mask)}, "
                       f"UR{sr.ur_t if prefix else sr.ur_base}, 0xea, !UPT",
                       pinned_ctrl(1 if tag else UNIFORM_PAIR_STALL))
        return [address, *tag, bump]
    # bump_first (archived plans): the order and pins as they shipped, the latch first.
    bump["control"] = pinned_ctrl(UALU_RAW_STALL)   # the ULOP3 reads the sum
    address = []
    if prefix:
        latch = smem_ring_latch_row(sr)
        latch["control"] = pinned_ctrl(UALU_RAW_STALL - len(tag))
        address += [latch, *tag]
    address.append(_row(f"ULOP3.LUT UR{sr.ur_a}, UR{sr.ur_p}, "
                        f"{hex(prefix - 1 if prefix else sr.mask)}, "
                        f"UR{sr.ur_t if prefix else sr.ur_base}, 0xea, !UPT",
                        pinned_ctrl(UNIFORM_PAIR_STALL)))
    return [bump, *address] if prefix else [bump, *address, *tag]


def smem_ring_latches_in_tail(sr: SmemRingPlan) -> bool:
    """Does each legacy tail carry the prefix latch ahead of the store?"""
    return bool(sr.prefix_slots) and not sr.bump_first and not smem_ring_pipelined(sr)


def sts_runs(regs: tuple) -> list[tuple]:
    """Cut consecutive batch registers into the widest aligned stores: [(bits, word, reg)]."""
    out = []
    i = 0
    while i < len(regs):
        r = regs[i]
        left = len(regs) - i
        # Register and word offset must both align: a .64 at word 13 lands at +0x4.
        if (left >= 4 and r % 4 == 0 and i % 4 == 0
                and all(regs[i + k] == r + k for k in range(4))):
            n = 4
        elif left >= 2 and r % 2 == 0 and i % 2 == 0 and regs[i + 1] == r + 1:
            n = 2
        else:
            n = 1
        out.append((32 * n, i, r))
        i += n
    return out


def _smem_ring_pre_ur_row(sr: SmemRingPlan) -> Optional[dict]:
    """Pipelined UR work placed inside the CS2R/fold shadow before the store."""
    step = 4 * sr.batch_words
    if sr.is_early:
        if sr.early_mode == "ushf":
            # URp += flag * step: the count stops at 0 once the ring is full (_early_count_init).
            return _row(f"UIMAD UR{sr.ur_p}, UR{sr.ur_t}, {hex(step)}, UR{sr.ur_p}",
                        pinned_ctrl(UALU_RAW_STALL))
        return _row(f"UIADD3 UR{sr.ur_p}, UPT, UPT, UR{sr.ur_p}, {hex(step)}, URZ",
                    pinned_ctrl(UALU_RAW_STALL))
    if sr.prefix_slots:
        prefix = sr.prefix_slots * step
        return _row(f"ULOP3.LUT UR{sr.ur_t}, UR{sr.ur_p}, {hex(prefix)}, UR{sr.ur_t}, 0xea, !UPT",
                    pinned_ctrl(UALU_RAW_STALL))
    return None


def _smem_ring_post_ur_rows(sr: SmemRingPlan, arch: Optional[str]) -> list[dict]:
    """Pipelined cursor update issued right after the batch's last store (for the next batch)."""
    step = 4 * sr.batch_words
    if sr.is_early:
        if sr.early_mode == "up":
            return [
                _row(f"@UP{sr.up_clamp} UIADD3 UR{sr.ur_a}, UPT, UPT, UR{sr.ur_a}, {hex(step)}, URZ",
                     pinned_ctrl(1)),
            ]
        if sr.early_mode == "uvimnmx":
            return [
                _row(f"UIADD3 UR{sr.ur_a}, UPT, UPT, UR{sr.ur_a}, {hex(step)}, URZ",
                     pinned_ctrl(UALU_RAW_STALL)),
                _row(f"UVIMNMX.U32 UR{sr.ur_a}, UR{sr.ur_a}, UR{sr.ur_t}, UPT",
                     pinned_ctrl(2)),
            ]
        if sr.early_mode == "ushf":
            # flag = URp's sign (1 while the ring has a slot left), then URa += flag * step.
            return [_row(f"USHF.R.U32.HI UR{sr.ur_t}, URZ, 0x1f, UR{sr.ur_p}",
                         pinned_ctrl(UALU_RAW_STALL)),
                    _row(f"UIMAD UR{sr.ur_a}, UR{sr.ur_t}, {hex(step)}, UR{sr.ur_a}",
                         pinned_ctrl(2))]
    prefix = sr.prefix_slots * step
    return [_row(f"ULOP3.LUT UR{sr.ur_a}, UR{sr.ur_p}, "
                 f"{hex(prefix - 1 if prefix else sr.mask)}, "
                 f"UR{sr.ur_t if prefix else sr.ur_base}, 0xea, !UPT",
                 pinned_ctrl(1 if arch in ("sm_90a", "sm_120a") else 2))]


def smem_ring_cursor_gap(sr: SmemRingPlan, arch: Optional[str]) -> int:
    """Pipelined rings: the cycles a batch's own rows, from its first to its first store, must
    give so that the store reads the URa the previous batch's tail moved (ring_uaddr_feed). That
    move is the tail's last row, and its stall counts; user rows between count as 0."""
    last = _smem_ring_post_ur_rows(sr, arch)[-1]
    words = last["sass"].split()
    assert words[2 if words[0].startswith("@") else 1] == f"UR{sr.ur_a},", last
    if sr.is_early:
        kind = "uiadd3" if sr.early_mode in ("up", "uvimnmx") else "uimad"
    else:
        kind = "ulop3"
    floor = ring_uaddr_feed(arch, kind=kind, is_global=sr.is_global)
    return floor - int(last["control"]["stall"])


def smem_ring_fold_rows(b: RingBatch, arch: Optional[str] = None, *,
                        is_global: bool = False,
                        pre_ur: Optional[dict] = None) -> list[dict]:
    """THE PACKED BRACKET: word 0 = tag | min(post - pre, RING_WAIT_MAX) << 8, using
    arch-exact RAW/WAW floors and optional ``b.fold_tmp`` + interleaved ``pre_ur`` row."""
    r0, r1 = b.regs[0], b.regs[1]
    rt = b.fold_tmp if b.fold_tmp is not None else r0
    s_add, s_min = ring_fold_raw_stalls(arch)
    min_stall = s_min if b.fold_tmp is not None else max(s_min, vimnmx_to_lea_waw(arch))
    lea_stall = ring_data_feed(arch, is_global=is_global, src="lea")
    if pre_ur is not None:
        # Issue IADD3[S1] -> pre_ur[S(s_add - 1)] -> VIMNMX, hiding pre_ur in IADD3's shadow!
        pre_row = dict(pre_ur, control=pinned_ctrl(max(1, s_add - 1)))
        add_row = _row(f"IADD3 R{rt}, PT, PT, R{r1}, -R{r0}, RZ", pinned_ctrl(1))
        mid = [add_row, pre_row]
    else:
        mid = [_row(f"IADD3 R{rt}, PT, PT, R{r1}, -R{r0}, RZ", pinned_ctrl(s_add))]
    return mid + [
        _row(_spell.min_u32(rt, rt, RING_WAIT_MAX, arch), pinned_ctrl(min_stall)),
        _row(f"LEA R{r0}, R{rt}, {hex(b.tag)}, {hex(RING_TAG_BITS)}",
             pinned_ctrl(lea_stall)),
    ]


def batch_pad_register(bank: tuple, words: int) -> Optional[int]:
    """The register that pads a ``words``-word batch on ``bank`` out to a whole aligned quad, or
    None: ``bank[3]`` for a 3-word batch when ``bank[0:4]`` is one aligned quad, ``bank[7]`` for
    a 7-word batch of an 8-register bank when ``bank[4:8]`` is one. The planner zeroes it at
    entry (``pad_zeros``) and ``batch_store_regs`` stores it, so both ask here."""
    if words == 3 and len(bank) >= 4:
        quad = tuple(bank[0:4])
    elif words == 7 and len(bank) == 8:
        quad = tuple(bank[4:8])
    else:
        return None
    if quad[0] % 4 == 0 and quad == tuple(quad[0] + k for k in range(4)):
        return quad[3]
    return None


def batch_store_regs(sr: SmemRingPlan, b: RingBatch) -> tuple:
    """Register tuple for store coalescing (padding 3w->4w and 7w->8w via entry-zeroed regs)."""
    if not sr.local_regs and sr.pad_zeros:
        bk = sr.bank2 if (sr.bank2 and tuple(b.regs[:b.words]) == tuple(sr.bank2[:b.words])) else sr.regs
        pad = batch_pad_register(bk, b.words)
        if pad is not None and pad in sr.pad_zeros:
            return tuple(bk[:b.words + 1])
    return tuple(b.regs[:b.words])


def smem_ring_tail_rows(sr: SmemRingPlan, b: RingBatch,
                        arch: Optional[str] = None) -> list[dict]:
    """Batch tail: pre-store UR/fold work hidden in CS2R shadow, widened STS/STG.E.EF
    stores, and pipelined post-store cursor update (which also carries the local-reg drain wait
    without an extra NOP)."""
    runs = sts_runs(batch_store_regs(sr, b))
    sb = sr.sb if b.sb is None else b.sb
    pipelined = smem_ring_pipelined(sr)
    post_ur = _smem_ring_post_ur_rows(sr, arch) if pipelined else []
    b2b = STG_B2B if sr.is_global else STS_B2B
    last_st_stall = (UNIFORM_PAIR_STALL
                     if (post_ur or sr.local_regs or sr.drain is not None) else 1)
    sts_total = (len(runs) - 1) * b2b + last_st_stall
    if pipelined:
        pre_ur = _smem_ring_pre_ur_row(sr)
        if b.packed:
            rows = []
            if smem_ring_head_in_tail(sr, b):
                step = 4 * sr.batch_words
                if sr.is_early and sr.early_mode == "up":
                    text = (f"UISETP.LT.U32.AND UP{sr.up_clamp}, UPT, UR{sr.ur_p}, "
                            f"{hex(sr.bytes - step)}, UP{sr.up_clamp}")
                else:
                    text = f"UIADD3 UR{sr.ur_p}, UPT, UPT, UR{sr.ur_p}, {hex(step)}, URZ"
                rows.append(_row(text, pinned_ctrl(max(1, cs2r_to_iadd3_raw(arch) - 1))))
            rows += smem_ring_fold_rows(b, arch, is_global=sr.is_global, pre_ur=pre_ur)
        elif pre_ur is not None:
            pre_ur = dict(pre_ur, control=pinned_ctrl(max(1, UALU_RAW_STALL - sts_total)))
            rows = [pre_ur]
        else:
            rows = []
    else:
        rows = [smem_ring_latch_row(sr)] if smem_ring_latches_in_tail(sr) else []
        rows += smem_ring_fold_rows(b, arch) if b.packed else []
    for k, (bits, word, reg) in enumerate(runs):
        suffix = {128: ".128", 64: ".64", 32: ""}[bits]
        off = 4 * word
        last = (k + 1 == len(runs))
        stall = b2b if not last else last_st_stall
        if sr.is_global:
            op = f"STG.E.EF{suffix} [RZ.U32+UR{sr.ur_a}{_imm(off) if off else ''}], R{reg}"
        else:
            op = f"STS{suffix} [UR{sr.ur_a}{_imm(off) if off else ''}], R{reg}"
        rows.append(_row(op, pinned_ctrl(stall, yld=0, rd=sb)))
    if pipelined:
        rows.extend(post_ur)
        if sr.local_regs:
            if post_ur:
                rows[-1]["control"]["wait_mask"] |= 1 << sb
                rows[-1]["control"]["yield"] = 0
            else:
                rows.extend(smem_ring_drain_rows(sr, sb))
    elif sr.local_regs:
        rows.extend(smem_ring_drain_rows(sr, sb))
    return rows


# Copy modes (SmemRingPlan.copy_mode, "lanes" by default).
RING_COPY_MODES = ("lanes", "single", "control")
RING_COPY_LOOP_LABEL = "ktime_ring_copy_loop"
RING_COPY_SINGLE_LABEL = "ktime_ring_copy_single"
RING_COPY_DONE_LABEL = "ktime_ring_copy_done"


def _ring_copy_width(kit: EpilogueKit) -> tuple:
    """(bits, words per chunk, data units) of the ring copy: the spare quad at 128 bits,
    else the bank width capped at 128, else the scratch alone."""
    if len(kit.r_spare) > 4:
        units = [int(kit.r_spare[4])]
        if kit.store_bits >= 128:
            units += [int(b) for bank in kit.r_banks for b in bank][:1]
        return 128, 4, units
    bits = min(kit.store_bits, 128)
    per = {128: 4, 64: 2, 32: 1}[bits]
    units = [int(base) for bank in kit.r_banks for base in bank]
    if not units:
        return 32, 1, [kit.r_tmp]
    return bits, per, units[:2]


def ring_copy_single_rows(kit: EpilogueKit, sr: SmemRingPlan,
                          start: int, *, ur_dst_ready: bool = False,
                          arch: Optional[str] = None) -> list[dict]:
    """Elected-lane copy: LDS then STG at the bank width, two loads in flight.

    When ``ur_dst_ready`` holds and more than ``RING_COPY_LONE_CHUNKS`` chunks must be copied,
    emits a compact ``RING_COPY_LONE_CHUNKS``-chunk loop over ``[R_tmp.U32+UR_base]`` instead of
    unrolling hundreds of ``LDS``/``STG`` pairs.
    """
    bits, per, units = _ring_copy_width(kit)
    suffix = {128: ".128", 64: ".64", 32: ""}[bits]
    wb = 4 * per
    n = sr.bytes // wb
    if (ur_dst_ready and sr.copy_mode != "control" and kit.p2 is not None
            and kit.r_tmp is not None and kit.r_tmp not in units and n > RING_COPY_LONE_CHUNKS):
        rl, pk, p2 = kit.r_tmp, kit.p, kit.p2
        k = RING_COPY_LONE_CHUNKS
        off_bytes = 4 * (META_WORDS + start) + kit.address_bias
        rows = []
        if off_bytes:
            rows += [_row(f"UMOV UR{kit.ur_t}, 0x1"),
                     _row(f"UIMAD.WIDE.U32 UR{kit.ur_base}, UR{kit.ur_t}, "
                          f"{hex(off_bytes)}, UR{kit.ur_base}")]
        rows.append(_row(f"MOV R{rl}, RZ"))
        body = []
        for c in range(0, k, len(units)):
            group = list(enumerate(range(c, min(k, c + len(units)))))
            body += [_row(f"@P{pk} LDS{suffix} R{units[j]}, "
                          f"[R{rl}+UR{sr.ur_base}{_imm(cc * wb) if cc else ''}]")
                     for j, cc in group]
            body += [_row(f"@P{pk} {_stg(kit, suffix)} [R{rl}.U32+UR{kit.ur_base}"
                          f"{_imm(cc * wb) if cc else ''}], R{units[j]}")
                     for j, cc in group]
        body[0]["label"] = RING_COPY_SINGLE_LABEL
        body += [_row(f"IADD3 R{rl}, PT, PT, R{rl}, {hex(k * wb)}, RZ"),
                 _row(f"ISETP.LT.U32.AND P{p2}, PT, R{rl}, {hex(sr.bytes)}, PT"),
                 _row(f"@P{p2} BRA `({RING_COPY_SINGLE_LABEL})")]
        return rows + body
    rows = []
    for c in range(0, n, len(units)):
        group = list(enumerate(range(c, min(n, c + len(units)))))
        rows += [_row(f"@P{kit.p} LDS{suffix} R{units[j]}, "
                      f"[UR{sr.ur_base}{_imm(cc * wb) if cc else ''}]") for j, cc in group]
        rows += [_store_row(kit, bits, META_WORDS + start + cc * per, units[j]) for j, cc in group]
    return rows


# The lanes copy's fallback moves this many chunks a pass: 16 LDS/STG rows plus the
# loop's own four, where the unrolled copy took two rows per chunk (128 at 1 KiB). A ring of
# this many chunks or fewer keeps the unrolled copy, which is then the shorter.
RING_COPY_LONE_CHUNKS = 8


def ring_copy_lone_rows(kit: EpilogueKit, sr: SmemRingPlan, start: int, *,
                        ur_dst_ready: bool = False, arch: Optional[str] = None,
                        bound_reg: Optional[int] = None) -> list[dict]:
    """THE FALLBACK as a loop: the lone active lane copies the ring
    RING_COPY_LONE_CHUNKS chunks a pass, using direct ``[Rl.U32+UR_base]`` addressing on
    ``UR_BASE_STG_ARCHES`` when ``ur_dst_ready`` holds (no ``IMAD.WIDE.U32`` inside the loop)."""
    bits, per, units = _ring_copy_width(kit)
    suffix = {128: ".128", 64: ".64", 32: ""}[bits]
    rl, rp = kit.r_spare[0], kit.r_spare[3]
    pk, wb = kit.p, 4 * per
    k = RING_COPY_LONE_CHUNKS
    if sr.bytes // wb <= k:
        rows = ring_copy_single_rows(kit, sr, start)
        rows[0]["label"] = RING_COPY_SINGLE_LABEL
        return rows
    base = 4 * (META_WORDS + start) + kit.address_bias
    bound_expr = f"R{bound_reg}" if bound_reg is not None else hex(sr.bytes)
    rows = []
    if not ur_dst_ready:
        rows = [_row(f"IMAD.WIDE.U32 R{rp}, R{rl}, 0x1, R{kit.r_addr}")]
        rows[0]["label"] = RING_COPY_SINGLE_LABEL
        for c in range(0, k, len(units)):
            group = list(enumerate(range(c, min(k, c + len(units)))))
            rows += [_row(f"@P{pk} LDS{suffix} R{units[j]}, "
                          f"[R{rl}+UR{sr.ur_base}{_imm(cc * wb) if cc else ''}]") for j, cc in group]
            if c + len(units) >= k:
                rows += [_row(f"IADD3 R{rl}, PT, PT, R{rl}, {hex(k * wb)}, RZ"),
                         _row(f"ISETP.LT.U32.AND P{kit.p2}, PT, R{rl}, {bound_expr}, PT")]
            for j, cc in group:
                asm_addr, dis_addr = _st_addr(kit, rp, base + cc * wb)
                rows.append(_row(f"@P{pk} {_stg(kit, suffix)} {asm_addr}, R{units[j]}",
                                 ledger=f"@P{pk} {_stg(kit, suffix)} {dis_addr}, R{units[j]}"))
        rows.append(_row(f"@P{kit.p2} BRA `({RING_COPY_SINGLE_LABEL})"))
        return rows
    for c in range(0, k, len(units)):
        group = list(enumerate(range(c, min(k, c + len(units)))))
        rows += [_row(f"@P{pk} LDS{suffix} R{units[j]}, "
                      f"[R{rl}+UR{sr.ur_base}{_imm(cc * wb) if cc else ''}]") for j, cc in group]
        for j, cc in group:
            rows.append(_row(f"@P{pk} {_stg(kit, suffix)} [R{rl}.U32+UR{kit.ur_base}"
                             f"{_imm(cc * wb) if cc else ''}], R{units[j]}"))
    rows[0]["label"] = RING_COPY_SINGLE_LABEL
    rows += [_row(f"IADD3 R{rl}, PT, PT, R{rl}, {hex(k * wb)}, RZ"),
             _row(f"ISETP.LT.U32.AND P{kit.p2}, PT, R{rl}, {bound_expr}, PT"),
             _row(f"@P{kit.p2} BRA `({RING_COPY_SINGLE_LABEL})")]
    return rows


def ring_copy_mode(kit: EpilogueKit, sr: SmemRingPlan,
                   warnings: Optional[list] = None,
                   counted: bool = False) -> str:
    """Settle the copy mode on the plan: "lanes", "single" or "control".

    A kit without the spare units, or a counted warp filter (the slot address is the
    elected lane's alone), falls back to "single", says so, and drops the shadow words so
    the record never claims a copy that did not run.
    """
    mode = sr.copy_mode
    if mode not in RING_COPY_MODES:
        raise KtimeError("ktime_sched_verify",
                         f"unknown ring copy mode {mode!r}: use "
                         f"{' or '.join(map(repr, RING_COPY_MODES))}")
    why = None
    if mode != "single" and (len(kit.r_spare) < 4 or kit.p2 is None):
        why = ("the block has no three spare R + even pair + second "
               "predicate for the copy by every active lane")
    elif mode != "single" and counted:
        # Unreachable from build_exit_block (it broadcasts the slot); kept for direct callers.
        why = ("the warp filter is counted and the slot was not "
               "broadcast: the slot address is the elected lane's alone")
    if why is not None:
        if warnings is not None:
            warnings.append(f"the ring's exit copy uses the elected lane "
                            f"only: {why}.")
        mode = "single"
        sr.copy_mode = "single"
        sr.shadow_start = -1
    if mode == "control" and sr.shadow_start < 0:
        raise KtimeError("ktime_sched_verify",
                         "control copy mode needs the shadow words "
                         "(driver bug)")
    return mode


def ring_copy_prologue_rows(kit: EpilogueKit, sr: SmemRingPlan,
                            fallback: bool, *, filtered: bool = True) -> list[dict]:
    """The lanes copy's rank prologue, hoisted before the slot stores so its S2R and
    POPC latencies hide under the gathers. Leaves Rl = my byte offset (past the ring for an
    excluded warp when ``filtered``) and Rm = the stride; the ``fallback`` lone-lane test runs
    at the top of ``ring_copy_loop_rows`` so ``P{kit.p2}`` stays free across ``slot_rows``."""
    del fallback
    rl, rm, ru = kit.r_spare[:3]
    p2, wb = kit.p2, 4 * _ring_copy_width(kit)[1]
    rows = [
        _row(f"VOTE.ANY R{rm}, PT, PT"),
        _row(f"S2R R{rl}, SR_LTMASK"),
        _row(f"POPC R{ru}, R{rm}"),
        _row(f"LOP3.LUT R{rl}, R{rm}, R{rl}, RZ, 0xc0, !PT"),
        _row(f"POPC R{rl}, R{rl}"),
        _row(f"IMAD.SHL.U32 R{rm}, R{ru}, {hex(wb)}, RZ"),
        _row(f"IMAD.SHL.U32 R{rl}, R{rl}, {hex(wb)}, RZ"),
    ]
    if filtered:
        # Pk is the elected lane's predicate with the filter folded in, so the vote over it
        # is the warp-uniform "does this warp store". ANDing Pk into the body predicate
        # instead copied one lane's chunks only (124 of 128 words wrong on k_lanes_exit).
        rows += [
            _row(f"VOTE.ANY R{ru}, PT, P{kit.p}"),
            _row(f"ISETP.EQ.U32.AND P{p2}, PT, R{ru}, RZ, PT"),
            _row(f"@P{p2} MOV R{rl}, {hex(sr.bytes)}"),
        ]
    return rows


def ring_copy_loop_rows(kit: EpilogueKit, sr: SmemRingPlan,
                        fallback: bool, *, ur_dst_ready: bool = False,
                        arch: Optional[str] = None) -> list[dict]:
    """Copy by every active lane, after the prologue and the slot stores.

    On ``UR_BASE_STG_ARCHES`` (``ur_dst_ready``), ``UR{kit.ur_base}`` is offset once before the
    loop so each store uses ``[R{x}.U32+UR{kit.ur_base}]`` without ``IMAD.WIDE.U32``, and
    ``R{rp}`` carries ``min(URp, sr.bytes)`` (when unbounded shadow compare is not needed).
    """
    bits, per, units = _ring_copy_width(kit)
    suffix = {128: ".128", 64: ".64", 32: ""}[bits]
    wb = 4 * per
    sp, p2, p3, a = kit.r_spare, kit.p2, kit.p3, kit.r_addr
    rl, rm, ru, rp = sp[:4]
    rl2 = sp[5] if len(sp) > 5 else None
    two = rl2 is not None and len(units) > 1 and p3 is not None
    lanes = [(p2, rl, units[0])] + ([(p3, rl2, units[1])] if two else [])
    off_bytes = 4 * (META_WORDS + sr.start) + kit.address_bias
    dynamic_bound = (
        ur_dst_ready
        and sr.copy_mode != "control"
        and not sr.bump_first
        and sr.bytes // wb > RING_COPY_LONE_CHUNKS)
    bound_reg = rp if dynamic_bound else None
    bound_expr = f"R{bound_reg}" if bound_reg is not None else hex(sr.bytes)
    pre: list[dict] = []
    if ur_dst_ready:
        if off_bytes:
            pre += [_row(f"UMOV UR{kit.ur_t}, 0x1"),
                    _row(f"UIMAD.WIDE.U32 UR{kit.ur_base}, UR{kit.ur_t}, "
                         f"{hex(off_bytes)}, UR{kit.ur_base}")]
        if dynamic_bound:
            pre.append(_row(f"MOV R{rp}, UR{sr.ur_p}"))
            if sr.is_early and sr.early_mode == "ushf":
                # URp counts up from -bytes to 0, so URp + bytes is written bytes when partial.
                pre.append(_row(f"IADD3 R{rp}, PT, PT, R{rp}, {hex(sr.bytes)}, RZ"))
            pre.append(_row(_spell.min_u32(rp, rp, sr.bytes, arch)))
            if sr.batch_words * 4 < wb:
                pre += [_row(f"IADD3 R{rp}, PT, PT, R{rp}, {hex(wb - 1)}, RZ"),
                        _row(f"LOP3.LUT R{rp}, R{rp}, {hex((~(wb - 1)) & 0xffffffff)}, "
                             f"RZ, 0xc0, !PT")]
    asm_addr, dis_addr = _st_addr(kit, rp, off_bytes)
    lone_test = ([_row(f"ISETP.EQ.U32.AND P{p2}, PT, R{rm}, {hex(wb)}, PT")]
                 if fallback else [])
    rows = lone_test + pre + ([_row(f"@P{p2} BRA `({RING_COPY_SINGLE_LABEL})")] if fallback else [])
    rows.append(_row(f"MOV R{ru}, RZ"))
    head = _row(f"ISETP.LT.U32.AND P{p2}, PT, R{rl}, {bound_expr}, PT")
    head["label"] = RING_COPY_LOOP_LABEL
    rows.append(head)
    if two:
        rows += [_row(f"IADD3 R{rl2}, PT, PT, R{rl}, R{rm}, RZ"),
                 _row(f"ISETP.LT.U32.AND P{p3}, PT, R{rl2}, {bound_expr}, PT")]
    rows += [_row(f"@P{p} LDS{suffix} R{q}, [R{x}+UR{sr.ur_base}]") for p, x, q in lanes]
    rows.append(_row(f"IADD3 R{ru}, PT, PT, R{ru}, R{rm}, {f'R{rm}' if two else 'RZ'}"))
    for p, x, q in lanes:
        if ur_dst_ready:
            rows.append(_row(f"@P{p} {_stg(kit, suffix)} [R{x}.U32+UR{kit.ur_base}], R{q}"))
        else:
            rows += [_row(f"@P{p} IMAD.WIDE.U32 R{rp}, R{x}, 0x1, R{a}"),
                     _row(f"@P{p} {_stg(kit, suffix)} {asm_addr}, R{q}",
                          ledger=f"@P{p} {_stg(kit, suffix)} {dis_addr}, R{q}")]
    rows += [_row(f"IADD3 R{rl}, PT, PT, R{lanes[-1][1]}, R{rm}, RZ"),
             _row(f"ISETP.LT.U32.AND P{p2}, PT, R{ru}, {bound_expr}, PT"),
             _row(f"@P{p2} BRA `({RING_COPY_LOOP_LABEL})")]
    if fallback:
        rows.append(_row(f"BRA `({RING_COPY_DONE_LABEL})"))
        rows += ring_copy_lone_rows(kit, sr, sr.start, ur_dst_ready=ur_dst_ready,
                                    arch=arch, bound_reg=bound_reg)
    return rows


def smem_ring_copy_rows(kit: EpilogueKit, sr: SmemRingPlan,
                        warnings: Optional[list] = None,
                        counted: bool = False, *, filtered: bool = True,
                        ur_dst_ready: bool = False,
                        arch: Optional[str] = None) -> list[dict]:
    """The whole copy, its prologue in line. ``filtered`` and ``ur_dst_ready`` mean what
    they mean to ``build_exit_block``, which emits the same rows around its slot stores."""
    mode = ring_copy_mode(kit, sr, warnings, counted)
    pro = ([] if mode == "single" else
           ring_copy_prologue_rows(kit, sr, fallback=mode == "lanes", filtered=filtered))
    return pro + _ring_copy_body(kit, sr, mode, ur_dst_ready=ur_dst_ready, arch=arch)

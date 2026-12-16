"""The ring drain's rows: its SASS, spelled from a ``SmemRingPlan`` and a ``RingDrainPlan``.

Every row is pinned, like the ring's own (a SCHED row near user rows makes the scheduler
re-derive their waits, which the identity gate refuses). Text is Blackwell's; ``spell.lower`` gives older
arches' spelling. Where each spelling and stall comes from:

- the bulk-copy rows and their control words: ptxas's own for ``cp.async.bulk`` (a
  k_ring_drain probe cubin, decoded): MEMBAR.ALL.CTA stall 6 arming a read barrier; FENCE.VIEW.ASYNC.S
  waiting on it and arming a write barrier; UBLKCP.G.S stall 1 waiting on that and arming a read
  barrier for its URs; UTMACMDFLUSH stall 2 arming SB0; DEPBAR.LE SB0 stall 8. ptxas gives the
  FENCE stall 1, but every row here that arms a barrier keeps ``SB_SET_FLOOR`` cycles to the
  next row (verifier rule S7: a wait less than 2 cycles after its setter is not seen).
- the take and the exit's maximum: ptxas's rows in a row probe (CUDA 13.4, compiled for
  sm_100a, sm_90a and sm_120a).
- a uniform predicate feeding a branch or guarding a uniform row: at least 12 cycles
  (``PRED_GUARD_STALL``); a vector predicate guarding a vector row: the scheduler's 13
  (``model.VPRED_RAW_STALL``).
- variable-latency rows (S2R, S2UR, LDC, LDCU, LDS, ATOMG, REDUX) arm one index, the row that
  reads the result waits on it, as the ring's entry rows do. A tail's block arms the index its
  batch's STS arm (``RingBatch.sb``, else the ring's ``sr.sb``), which the planner proved free of
  kernel events there; the entry and the exit use ``sr.sb``.
- ``USTGR`` assembles an immediate only with bit 5 set (``epilogue.BASE_LEAD``), so the pool
  owner's three words go out from a base 0x20 past them, at -0x20, -0x1c and -0x18.

Labels ride the rows (``row["label"]``) and branches name them as ``\\`(label)``; the emitter
turns them into row distances inside the tail's group (``Emitter.emit_labelled_group``). A
tail's end label (``tail_labels``) names the group's own last row, a NOP (``landing_row``), so
no branch of the group targets a row outside it.
"""
from __future__ import annotations

from typing import List, Optional

from .driver.ringdrain import (BULK_SB, DRAIN_GROUP_SLOTS, HEAD_OVERRUN_BIT, HEAD_POOL_FULL_BIT,
                               OWNER_MAGIC, DrainSite, RingDrainPlan, due_ceiling)
# This module imports epilogue at the top, so epilogue imports this one inside its functions.
from . import spell as _spell
from .epilogue import (BASE_LEAD, SETUP_SRC_STALL, _imm, _row, alu_ctrl, pinned_ctrl, src_ctrl,
                       use_ctrl, ustgr_ctrl)
from .emit_law import _is_uniform
from .model import UALU_RAW_STALL, UNIFORM_PAIR_STALL, VPRED_RAW_STALL, SmemRingPlan


# UISETP -> BRA.U on the uniform predicate it writes: 12 cycles. Both sources are OBSERVED
# values, not NVIDIA contracts, and NVIDIA publishes no latency for it, so this is a minimum
# only. KernelBox ``sass_lookup`` on sm_100a gives the timing law's pred_guard as 10 cycles
# (pred_data 4). The repo's own measurement is higher: an UP writer 6 cycles before
# its BRA.U hung H100 shards and 12 passed (epilogue.EXIT_VOTE_SPACER_STALL), and the exact
# audit (driver.exit_vote_guard) checks every inserted branch against nvidia_mimicry's floors
# and refuses a floor table above 12. So the drain takes the larger, 12; a run that shows
# otherwise raises it.
PRED_GUARD_STALL = 12
# A row that arms a barrier keeps this many cycles to the next row, which may wait on it
# (verifier rule S7, emit_law).
SB_SET_FLOOR = 2
MEMBAR_STALL, FENCE_STALL, UBLKCP_STALL, FLUSH_STALL, DEPBAR_STALL = 6, SB_SET_FLOOR, 1, 2, 8
# The tail's landing NOP (landing_row): one issue cycle on every pass, due or not.
LANDING_STALL = 1


def rewrite_ctrl(sb: int) -> dict:
    """An LDCU that rewrites a pair an earlier row of ours may still read (a USTGR's or an
    UBLKCP's URs): it waits on their index first, then arms it for its own result."""
    return pinned_ctrl(SETUP_SRC_STALL, yld=0, wr=sb, wait=1 << sb)


def _log2(n: int) -> int:
    assert n > 0 and n & (n - 1) == 0, n
    return n.bit_length() - 1


def _u(v: int) -> str:
    """A 32-bit immediate as nvdisasm prints it: negative values as -0x..."""
    v &= 0xffffffff
    return hex(v) if v < 0x80000000 else f"-{hex((1 << 32) - v)}"


def _bra(target: str, pred: Optional[str] = None, stall: int = 1,
         wait: Optional[int] = None) -> dict:
    """``BRA.U UPn, `(target)`` on a uniform predicate (a row probe: ptxas's spelling on
    sm_100a and sm_120a, and a k_ring_drain probe's on sm_90a), or the repo's own unconditional
    ``BRA `(target)``. ``wait``: a scoreboard the branch waits on first."""
    text = f"BRA.U {pred}, `({target})" if pred else f"BRA `({target})"
    return _row(text, pinned_ctrl(stall, wait=0 if wait is None else 1 << wait))


def _label(row: dict, name: str) -> dict:
    row["label"] = name
    return row


def tail_labels(tag: int) -> tuple:
    """(the copy block's label stem, its end label) for one batch's tail: unique per kernel."""
    label = f"ktime_drain_{tag}"
    return label, f"{label}_end"


def waits_row(dp: RingDrainPlan, tag: int, stall: int = 1) -> Optional[dict]:
    """The head's count: URwaits += the waits this batch writes, beside the ring's byte count, so
    the warp's head knows every wait it wrote and the reader can count the ones it lost. None for
    a batch that writes no wait."""
    n = dp.waits[tag]
    if not n:
        return None
    return _row(f"UIADD3 UR{dp.ur_waits}, UPT, UPT, UR{dp.ur_waits}, {hex(n)}, URZ",
                pinned_ctrl(stall))


def due_test_row(sr: SmemRingPlan, dp: RingDrainPlan, stall: int = 1) -> dict:
    """The hot path's test, at the head once the byte count is final: UPd = P < due."""
    return _row(f"UISETP.LT.U32.AND UP{dp.up}, UPT, UR{sr.ur_p}, UR{dp.ur_due}, UPT",
                pinned_ctrl(stall))


def drain_head_rows(sr: SmemRingPlan, dp: RingDrainPlan, tag: int, head: List[dict],
                    test: bool = True) -> list:
    """The ring's head rows, then the waits count and the due test. The test reads the bumped
    byte count, so it issues at least UALU_RAW_STALL cycles after the bump; the emitter keeps
    it PRED_GUARD_STALL cycles ahead of the tail's branch. A tail with no copy block (``test``
    false) needs no test, but its batch's waits are still counted. When the head ends in its
    uniform bump, a count row right behind it keeps the scheduler's
    UNIFORM_PAIR_STALL from it, because the two are independent uniform ops."""
    rows = [dict(r) for r in head]
    last = rows[-1]["control"]
    if (waits_row(dp, tag) is not None and _is_uniform(rows[-1]["sass"])
            and int(last["stall"]) < UNIFORM_PAIR_STALL):
        rows[-1] = dict(rows[-1], control=dict(last, stall=UNIFORM_PAIR_STALL))
    if not test:
        count = waits_row(dp, tag)
        return rows + ([count] if count is not None else [])
    bump = next(i for i, r in enumerate(rows) if r["sass"].startswith(f"UIADD3 UR{sr.ur_p},"))
    have = sum(int(r["control"]["stall"]) for r in rows[bump:])
    gap = max(1, UALU_RAW_STALL - have)
    count = waits_row(dp, tag, gap)
    if count is None and have < UALU_RAW_STALL:
        # No count row to fill the gap: the head's last row waits it out instead.
        last = rows[-1]["control"]
        rows[-1] = dict(rows[-1], control=dict(last, stall=int(last["stall"]) + UALU_RAW_STALL
                                               - have))
    return rows + ([count] if count is not None else []) + [due_test_row(sr, dp)]


def due_branch_row(dp: RingDrainPlan, end: str) -> dict:
    """The hot path's branch, after the tail's stores: past the copy block when nothing is due."""
    return _bra(end, f"UP{dp.up}")


def landing_row(end: str) -> dict:
    """A tail group's last row, labelled ``end``: the NOP that the hot path's branch and every way
    out of the copy block land on. The SASS editor anchors an inserted branch only to a row in
    place when its op goes in, and the emitter's phase 2 can put another batch's capture between
    a tail and the kernel row after it, so a branch to that kernel row would skip the capture.
    A row of the group's own keeps every target inside the group."""
    return _label(_row("NOP", pinned_ctrl(LANDING_STALL)), end)


def drain_tail_rows(sr: SmemRingPlan, dp: RingDrainPlan, tag: int, tail: List[dict], *,
                    site: Optional[DrainSite], fixed_param: int, pool_param: int,
                    desc_param: int, sb: Optional[int] = None) -> list:
    """A batch tail in drain mode, for ``emit_labelled_group``: the ring's tail rows, the branch
    past the block, the copy block, whose first row waits on the tail's store barrier ``sb``
    (the ring's by default) before it reuses a batch register, and the landing row."""
    label, end = tail_labels(tag)
    sb = sr.sb if sb is None else sb
    block = copy_block_rows(sr, dp, label=label, site=site, fixed_param=fixed_param,
                            pool_param=pool_param, desc_param=desc_param, mode="due", done=end,
                            sb=sb)
    block[0] = dict(block[0], control=dict(block[0]["control"],
                                           wait_mask=block[0]["control"]["wait_mask"] | 1 << sb))
    return [*tail, due_branch_row(dp, end), *block, landing_row(end)]


def _copy_rows(sr: SmemRingPlan, dp: RingDrainPlan, sb: int, settle: bool = False) -> list:
    """Copy chunk k = due / Q - 2 from the ring to URd (set by the caller). ``settle``: wait
    for the copy to finish reading the ring (``RingDrainPlan.settles_copies``)."""
    q = dp.chunk_bytes
    wait = [_row(f"DEPBAR.LE SB{BULK_SB}, 0x0", pinned_ctrl(DEPBAR_STALL))] if settle else []
    return [
        _row("MEMBAR.ALL.CTA", pinned_ctrl(MEMBAR_STALL, rd=sb)),
        _row("FENCE.VIEW.ASYNC.S", pinned_ctrl(FENCE_STALL, wr=sb, wait=1 << sb)),
        # The ring is a plain circle at URbase (ring-sized, so OR is add), and CTA rank 0
        # (the drain refuses a real cluster, of more than one CTA or a shape set at launch,
        # smemring._smem_ring_plan, since its base carries the rank): this is UBLKCP's
        # shared::cta address.
        _row(f"UIADD3 UR{sr.ur_a}, UPT, UPT, UR{dp.ur_due}, {_u(-2 * q)}, URZ",
             use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"ULOP3.LUT UR{sr.ur_a}, UR{sr.ur_a}, {hex(sr.mask)}, UR{sr.ur_base}, 0xea, !UPT",
             alu_ctrl(UALU_RAW_STALL)),
        _row(f"UMOV UR{sr.ur_t}, {hex(q // 16)}", alu_ctrl(UALU_RAW_STALL)),
        _row(f"UBLKCP.G.S [UR{dp.ur_dst}], [UR{sr.ur_a}], UR{sr.ur_t}",
             pinned_ctrl(UBLKCP_STALL, rd=sb, wait=1 << sb)),
        _row("UTMACMDFLUSH", pinned_ctrl(FLUSH_STALL, rd=BULK_SB)),
        *wait,
    ]


def _fixed_dst_rows(sr: SmemRingPlan, dp: RingDrainPlan, fixed_param: int, sb: int) -> list:
    """URd = fixed + (k * N + w + 1) * Q, k = due / Q - 2 (driver/ringdrain.fixed_offset)."""
    s, q = dp.sizes, dp.chunk_bytes
    return [
        _row(f"USHF.R.U32.HI UR{sr.ur_t}, URZ, {hex(_log2(q))}, UR{dp.ur_due}",
             use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"UIMAD UR{sr.ur_t}, UR{sr.ur_t}, {hex(s.n_warps)}, UR{sr.ur_w}",
             alu_ctrl(UALU_RAW_STALL)),
        _row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{sr.ur_t}, {_u(1 - 2 * s.n_warps)}, URZ",
             alu_ctrl(UALU_RAW_STALL)),
        _row(f"LDCU.64 UR{dp.ur_dst}, c[0x0][{hex(fixed_param)}]", src_ctrl(sb)),
        _row(f"UIMAD.WIDE.U32 UR{dp.ur_dst}, UR{sr.ur_t}, {hex(q)}, UR{dp.ur_dst}",
             use_ctrl(sb, UALU_RAW_STALL)),
    ]


def _take_rows(sr: SmemRingPlan, dp: RingDrainPlan, site: DrainSite, pool_param: int,
               desc_param: int, sb: int) -> list:
    """One lane adds 8 to the pool's counter and the warp's OR hands the old value to URslot:
    the group's first slot (every group starts at a multiple of 8)."""
    a, v, p = site.pair, site.r, site.p
    return [
        _row(f"S2R R{v}, SR_LTMASK", src_ctrl(sb)),
        _row(f"VOTEU.ANY UR{sr.ur_t}, UPT, PT", alu_ctrl(UALU_RAW_STALL)),
        # Between rows of other control words, so it shares its control word with no row: lowered
        # to ULDC on sm_90a it arms no barrier (emit.Emitter._insert, _insert_whole).
        _row(f"LDCU.64 UR{dp.ur_dst}, c[0x0][{hex(desc_param)}]", src_ctrl(sb)),
        _row(f"LOP3.LUT R{v}, R{v}, UR{sr.ur_t}, RZ, 0xc0, !PT", use_ctrl(sb, UALU_RAW_STALL)),
        # P: some active lane sits below mine, so I am not the one that takes. The guarded
        # MOV reads P VPRED_RAW_STALL cycles on: this row's stall and the MOV's 1.
        _row(f"ISETP.NE.U32.AND P{p}, PT, R{v}, RZ, PT", alu_ctrl(VPRED_RAW_STALL - 1)),
        _row(f"MOV R{v}, {hex(DRAIN_GROUP_SLOTS)}", alu_ctrl(1)),
        _row(f"@P{p} MOV R{v}, RZ", alu_ctrl(1)),
        _row(f"LDC.64 R{a}, c[0x0][{hex(pool_param)}]", src_ctrl(sb)),
        _row(f"@!P{p} ATOMG.E.ADD.STRONG.GPU PT, R{v}, desc[UR{dp.ur_dst}][R{a}.64], R{v}",
             pinned_ctrl(SB_SET_FLOOR, wr=sb, wait=1 << sb)),
        _row(f"REDUX.OR UR{dp.ur_slot}, R{v}", pinned_ctrl(SB_SET_FLOOR, wr=sb, wait=1 << sb)),
    ]


def _pool_dst_rows(sr: SmemRingPlan, dp: RingDrainPlan, pool_param: int, sb: int) -> list:
    """URd = pool + (slot + 1) * (Q + 16), the slot's data, after its owner (warp, chunk, magic)
    went out at pool + (slot + 1) * (Q + 16) + Q from a base 0x20 past it (USTGR's bit-5 rule,
    ``epilogue.BASE_LEAD``)."""
    s, q, lead = dp.sizes, dp.chunk_bytes, BASE_LEAD
    t, a, d = f"UR{sr.ur_t}", f"UR{sr.ur_a}", f"UR{dp.ur_dst}"
    return [
        _row(f"UIADD3 {t}, UPT, UPT, UR{dp.ur_slot}, 0x1, URZ", use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"UIMAD {a}, {t}, {hex(s.slot_bytes)}, URZ", alu_ctrl(UALU_RAW_STALL)),
        _row(f"UIADD3 {a}, UPT, UPT, {a}, {hex(q + lead)}, URZ", alu_ctrl(UALU_RAW_STALL)),
        _row(f"LDCU.64 {d}, c[0x0][{hex(pool_param)}]", src_ctrl(sb)),
        _row(f"UIMAD.WIDE.U32 {d}, {a}, 0x1, {d}", use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"USTGR.E.NA.STRONG.GPU [{d}{_imm(-lead)}], UR{sr.ur_w}", ustgr_ctrl(sb)),
        _row(f"USHF.R.U32.HI {a}, URZ, {hex(_log2(q))}, UR{dp.ur_due}",
             use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"UIADD3 {a}, UPT, UPT, {a}, -0x2, URZ", alu_ctrl(UALU_RAW_STALL)),
        _row(f"USTGR.E.NA.STRONG.GPU [{d}{_imm(4 - lead)}], {a}", ustgr_ctrl(sb)),
        _row(f"UMOV {a}, {hex(OWNER_MAGIC)}", use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"USTGR.E.NA.STRONG.GPU [{d}{_imm(8 - lead)}], {a}", ustgr_ctrl(sb)),
        # The owner's base: the USTGRs before it may still read the pair.
        _row(f"LDCU.64 {d}, c[0x0][{hex(pool_param)}]", rewrite_ctrl(sb)),
        _row(f"UIMAD.WIDE.U32 {d}, {t}, {hex(s.slot_bytes)}, {d}", use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"UIADD3 UR{dp.ur_slot}, UPT, UPT, UR{dp.ur_slot}, 0x1, URZ",
             alu_ctrl(UALU_RAW_STALL)),
    ]


def copy_block_rows(sr: SmemRingPlan, dp: RingDrainPlan, *, label: str,
                    site: Optional[DrainSite], fixed_param: int, pool_param: int,
                    desc_param: int, done: str, mode: str = "due",
                    sb: Optional[int] = None) -> list:
    """Copy chunk k = due / Q - 2 to its fixed row or pool slot while one is ready, testing at
    the top, so a stale hot-path predicate costs a test and never an early copy. ``mode`` "due"
    (a tail): ready while P >= due. "full" (the exit): ready while the chunk is full,
    P >= due - Q. "once" (the exit's partial chunk, which the exit gates itself): copy it and
    stop, leaving due. A chunk the ring overwrote first sets the head's overrun bit; a pool chunk
    without ``site`` waits for a later tail; a full pool skips the copy, sets the head's
    pool-full bit and marks the warp's slot so the warp takes no further group. Every way out
    goes to ``done``. In a tail's block of a plan that
    ``settles_copies``, each copy waits for itself, so none is in flight when the block leaves."""
    if mode not in ("due", "full", "once"):
        raise ValueError(f"copy block mode {mode!r}")
    s, q, up = dp.sizes, dp.chunk_bytes, f"UP{dp.up}"
    sb = sr.sb if sb is None else sb
    lb = {k: f"{label}_{k}" for k in ("loop", "pool", "use", "full", "over", "next")}
    settle = mode == "due" and dp.settles_copies
    if mode == "due":
        top = [_row(f"UISETP.LT.U32.AND {up}, UPT, UR{sr.ur_p}, UR{dp.ur_due}, UPT",
                    pinned_ctrl(PRED_GUARD_STALL)),
               _bra(done, up)]
    elif mode == "full":
        top = [_row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{dp.ur_due}, {_u(-q)}, URZ",
                    alu_ctrl(UALU_RAW_STALL)),
               _row(f"UISETP.LT.U32.AND {up}, UPT, UR{sr.ur_p}, UR{sr.ur_t}, UPT",
                    pinned_ctrl(PRED_GUARD_STALL)),
               _bra(done, up)]
    else:
        top = []
    # The ceiling: at due_ceiling the drain stops, so due and due + 2Q
    # never wrap past 2 ** 32 and a warp nearing the ring's 4 GiB limit leaves at once.
    # nvdisasm spells due >= ceiling as GT ceiling - 1 with a negative immediate, on sm_100a,
    # sm_103a and sm_120a alike (the k_ceiling probe in the drain's row evidence).
    ceiling = [_row(f"UISETP.GT.U32.AND {up}, UPT, UR{dp.ur_due}, {_u(due_ceiling(q) - 1)}, UPT",
                    pinned_ctrl(PRED_GUARD_STALL)),
               _bra(done, up)]
    rows = [
        *top,
        *ceiling,
        _row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{dp.ur_due}, {hex(2 * q)}, URZ",
             alu_ctrl(UALU_RAW_STALL)),
        _row(f"UISETP.GT.U32.AND {up}, UPT, UR{sr.ur_p}, UR{sr.ur_t}, UPT",
             pinned_ctrl(PRED_GUARD_STALL)),
        _bra(lb["over"], up),
        _row(f"DEPBAR.LE SB{BULK_SB}, 0x0", pinned_ctrl(DEPBAR_STALL)),
        _row(f"UISETP.GE.U32.AND {up}, UPT, UR{dp.ur_due}, {hex((s.fixed_slots + 2) * q)}, UPT",
             pinned_ctrl(PRED_GUARD_STALL)),
        _bra(lb["pool"], up),
        *_fixed_dst_rows(sr, dp, fixed_param, sb),
        *_copy_rows(sr, dp, sb, settle),
        _bra(lb["next"]),
    ]
    _label(rows[0], lb["loop"])
    if site is None:
        rows.append(_label(_bra(done), lb["pool"]))
    else:
        rows += [
            _label(_row(f"ULOP3.LUT UR{sr.ur_t}, UR{dp.ur_slot}, {hex(DRAIN_GROUP_SLOTS - 1)}, "
                        f"URZ, 0xc0, !UPT", alu_ctrl(UALU_RAW_STALL)), lb["pool"]),
            _row(f"UISETP.NE.U32.AND {up}, UPT, UR{sr.ur_t}, URZ, UPT",
                 pinned_ctrl(PRED_GUARD_STALL)),
            _bra(lb["use"], up),
            *_take_rows(sr, dp, site, pool_param, desc_param, sb),
            _label(_row(f"UISETP.GE.U32.AND {up}, UPT, UR{dp.ur_slot}, {hex(s.pool_slots)}, "
                        f"UPT", use_ctrl(sb, PRED_GUARD_STALL)), lb["use"]),
            _bra(lb["full"], up),
            *_pool_dst_rows(sr, dp, pool_param, sb),
            *_copy_rows(sr, dp, sb, settle),
            _bra(lb["next"]),
            # A full pool: the copy is skipped, and the slot's low bit is set, so the slot never
            # stands at a group boundary again and the warp never takes again.
            # So the 32-bit counter ends at most one group per warp past the pool and
            # cannot wrap, where before a refused warp took 8 more slots for every 8 chunks it
            # wrote. The chunk's waits are already in URwaits, so the reader finds them missing
            # and counts them lost, and the pool-full bit tells it the pool refused one of this
            # warp's chunks.
            _label(_row(f"ULOP3.LUT UR{dp.ur_slot}, UR{dp.ur_slot}, 0x1, URZ, 0xfc, !UPT",
                        alu_ctrl(UALU_RAW_STALL)), lb["full"]),
            _row(f"ULOP3.LUT UR{dp.ur_waits}, UR{dp.ur_waits}, {hex(HEAD_POOL_FULL_BIT)}, URZ, "
                 f"0xfc, !UPT", alu_ctrl(UALU_RAW_STALL)),
            _bra(lb["next"]),
        ]
    rows.append(_label(_row(f"ULOP3.LUT UR{dp.ur_waits}, UR{dp.ur_waits}, "
                            f"{hex(HEAD_OVERRUN_BIT)}, URZ, 0xfc, !UPT",
                            alu_ctrl(UALU_RAW_STALL)), lb["over"]))
    if mode == "once":
        # The copy's UBLKCP may still read URt, URa and URd, which the exit's next rows rewrite.
        rows.append(_label(_bra(done, wait=sb), lb["next"]))
        return rows
    rows += [_label(_row(f"UIADD3 UR{dp.ur_due}, UPT, UPT, UR{dp.ur_due}, {hex(q)}, URZ",
                         use_ctrl(sb, UALU_RAW_STALL)), lb["next"]),
             _bra(lb["loop"])]
    return rows


def exit_rows(sr: SmemRingPlan, dp: RingDrainPlan, *, arch: str, site: DrainSite,
              one_lane: int, fixed_param: int, pool_param: int, desc_param: int) -> list:
    """The exit block's drain, before its slot stores (so the head words they store are final):
    every full chunk not yet copied, then the partial chunk, the rows-used maximum, and a wait so
    no copy still reads shared memory at EXIT. The block runs once per warp, for its last lanes:
    a site of a non-uniform EXIT branches to it only when no lane remains
    (``epilogue.exit_site_rows``), so no lane writes the ring after this copy.
    ``site``: the exit kit's spare registers; ``one_lane``: the kit's elected-lane predicate."""
    q, up, lab = dp.chunk_bytes, f"UP{dp.up}", "ktime_drain_exit"
    part, used, end = f"{lab}_partial", f"{lab}_used", f"{lab}_end"
    rows = [
        _row(f"DEPBAR.LE SB{BULK_SB}, 0x0", pinned_ctrl(DEPBAR_STALL)),
        *copy_block_rows(sr, dp, label=f"{lab}_full", site=site, fixed_param=fixed_param,
                         pool_param=pool_param, desc_param=desc_param, mode="full", done=part),
        _label(_row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{dp.ur_due}, {_u(-2 * q)}, URZ",
                    alu_ctrl(UALU_RAW_STALL)), part),
        _row(f"UISETP.LE.U32.AND {up}, UPT, UR{sr.ur_p}, UR{sr.ur_t}, UPT",
             pinned_ctrl(PRED_GUARD_STALL)),
        _bra(used, up),
        *copy_block_rows(sr, dp, label=f"{lab}_part", site=site, fixed_param=fixed_param,
                         pool_param=pool_param, desc_param=desc_param, mode="once", done=used),
    ]
    a, v, p1 = site.pair, site.r, one_lane
    from_p, shift = f"{lab}_used_p", f"{lab}_used_shift"
    rows += [
        # Rows after row 0 that this warp wrote: min((X - 1) / Q, F - 1) when X > Q, where
        # X = max(P, D) and D = due - 2Q, the bytes of the chunks already copied or lost.
        # Without a wrap P >= D, so X is P, as it always was. A warp stopped at the ceiling
        # whose kernel wrote on until P wrapped still keeps the fixed rows it copied.
        # Every row here reuses a form the copy block or this block spelled
        # before, so no arch needs a new probe.
        _label(_row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{dp.ur_due}, {_u(-2 * q)}, URZ",
                    alu_ctrl(UALU_RAW_STALL)), used),
        _row(f"UISETP.GT.U32.AND {up}, UPT, UR{sr.ur_p}, UR{sr.ur_t}, UPT",
             pinned_ctrl(PRED_GUARD_STALL)),
        _bra(from_p, up),
        # X = D (P <= D): no row after row 0 when D <= Q, else URt = D - 1.
        _row(f"UISETP.LE.U32.AND {up}, UPT, UR{sr.ur_t}, {hex(q)}, UPT",
             pinned_ctrl(PRED_GUARD_STALL)),
        _bra(end, up),
        _row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{sr.ur_t}, -0x1, URZ", alu_ctrl(UALU_RAW_STALL)),
        _bra(shift),
        # X = P (P > D): no row after row 0 when P <= Q, else URt = P - 1.
        _label(_row(f"UISETP.LE.U32.AND {up}, UPT, UR{sr.ur_p}, {hex(q)}, UPT",
                    pinned_ctrl(PRED_GUARD_STALL)), from_p),
        _bra(end, up),
        _row(f"UIADD3 UR{sr.ur_t}, UPT, UPT, UR{sr.ur_p}, -0x1, URZ", alu_ctrl(UALU_RAW_STALL)),
        _label(_row(f"USHF.R.U32.HI UR{sr.ur_t}, URZ, {hex(_log2(q))}, UR{sr.ur_t}",
                    alu_ctrl(UALU_RAW_STALL)), shift),
        _row(f"MOV R{v}, UR{sr.ur_t}", alu_ctrl(UALU_RAW_STALL)),
        _row(_spell.min_u32(v, v, dp.sizes.fixed_slots - 1, arch), alu_ctrl(UALU_RAW_STALL)),
        _row(f"LDC.64 R{a}, c[0x0][{hex(fixed_param)}]", src_ctrl(sr.sb)),
        # The partial chunk's UBLKCP may still read the pair: no row since has waited on it.
        _row(f"LDCU.64 UR{dp.ur_dst}, c[0x0][{hex(desc_param)}]", rewrite_ctrl(sr.sb)),
        _row(f"@P{p1} REDG.E.MAX.STRONG.GPU desc[UR{dp.ur_dst}][R{a}.64], R{v}",
             pinned_ctrl(SB_SET_FLOOR, rd=sr.sb, wait=1 << sr.sb)),
        _label(_row(f"DEPBAR.LE SB{BULK_SB}, 0x0", pinned_ctrl(DEPBAR_STALL, wait=1 << sr.sb)),
               end),
    ]
    return rows


def entry_rows(sr: SmemRingPlan, dp: RingDrainPlan, *, warps_per_cta: int,
               grid: tuple) -> list:
    """After the ring's entry rows: URw becomes the global warp index (CTA-major, x fastest),
    the first chunk falls due at 2Q, and a warp past the recorded N is never due."""
    sb, w = sr.sb, sr.ur_w
    gx, gy, _gz = (tuple(grid) + (1, 1, 1))[:3]
    rows = [_row(f"S2UR UR{sr.ur_t}, SR_CTAID.X", src_ctrl(sb))]
    if gy > 1 or _gz > 1:
        rows += [_row(f"S2UR UR{sr.ur_a}, SR_CTAID.Y", src_ctrl(sb)),
                 _row(f"UIMAD UR{sr.ur_a}, UR{sr.ur_a}, {hex(gx)}, UR{sr.ur_t}",
                      use_ctrl(sb, UALU_RAW_STALL)),
                 _row(f"UMOV UR{sr.ur_t}, UR{sr.ur_a}", alu_ctrl(UALU_RAW_STALL))]
    if _gz > 1:
        rows += [_row(f"S2UR UR{sr.ur_a}, SR_CTAID.Z", src_ctrl(sb)),
                 _row(f"UIMAD UR{sr.ur_a}, UR{sr.ur_a}, {hex(gx * gy)}, UR{sr.ur_t}",
                      use_ctrl(sb, UALU_RAW_STALL)),
                 _row(f"UMOV UR{sr.ur_t}, UR{sr.ur_a}", alu_ctrl(UALU_RAW_STALL))]
    rows += [
        _row(f"UIMAD UR{w}, UR{sr.ur_t}, {hex(warps_per_cta)}, UR{w}",
             use_ctrl(sb, UALU_RAW_STALL)),
        _row(f"UMOV UR{dp.ur_due}, {hex(2 * dp.chunk_bytes)}", alu_ctrl(1)),
        _row(f"UMOV UR{dp.ur_slot}, URZ", alu_ctrl(1)),
        _row(f"UMOV UR{dp.ur_waits}, URZ", alu_ctrl(1)),
        _row(f"UISETP.GE.U32.AND UP{dp.up}, UPT, UR{w}, {hex(dp.sizes.n_warps)}, UPT",
             pinned_ctrl(PRED_GUARD_STALL, yld=0)),
        _row(f"@UP{dp.up} UIADD3 UR{dp.ur_due}, UPT, UPT, URZ, -0x1, URZ",
             alu_ctrl(UALU_RAW_STALL)),
    ]
    return rows

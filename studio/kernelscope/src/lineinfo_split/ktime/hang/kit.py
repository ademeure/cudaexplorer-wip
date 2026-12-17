"""What a hang capture stores: the kit's registers, the record layout and the emitted stores."""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...sasstext import base_opcode as _base_opcode
from .. import epilogue as epi
from .. import regcount as regcount_mod
from ..emit import STORE_RD_FLOOR
from ..model import (KtimeError, KtimePlan, PlannedPoint, SPAN_KINDS, VPRED_RAW_STALL,
                     WAIT_KINDS, branch_target_cause, branch_target_note, rows_list)


#: meta word 2 of a record a warp wrote at entry
FLAG_ENTERED = 1
#: meta word 4: the lanes the warp launched with; one lanes word per EXIT follows the fixed five
LAUNCHED_WORD = 4
META_FIXED = 5
#: the clock-array words every record starts with
ENTRY_SLOT, GT_SLOT = 0, 1
#: the rules a document's groups and headline follow: 2 = a group is one location, and a warp is
#: in a wait only when the wait's post is placed; older documents are re-read (``recheck``)
RULES = 2
#: a 64-bit CS2R's stall before the store reading its pair (CS2R_RESULT_FLOOR is the .32 form's)
CS2R64_FLOOR = 8
#: VOTE -> LOP3/REDG stall: 4 on sm_90a/100a/103a, 5 on sm_120a
VOTE_RESULT_FLOOR = 5
#: LOP3 -> REDG stall: 5 across sm_90a/100a/103a/120a
LOP3_RESULT_FLOOR = 5
#: MOV -> STG.E stall: 5 across sm_90a/100a/103a/120a
MOV_RESULT_FLOOR = 5
#: the most the scheduler of record asks between a predicate's writer and a guard read (its
#: predicate-guard law is 13, its evidence floor 15); ``emit_exits`` meets it by construction
GUARD_READ_FLOOR = 15
#: every kind with two words and two stamps: the waits and the named spans (pre and post)
PAIR_KINDS = WAIT_KINDS + SPAN_KINDS
_CF_ROOTS = ("BRA", "BRX", "JMP", "JMX", "CAL", "CALL", "RET", "EXIT", "BSYNC", "KILL", "BREAK")


def _root(text: str) -> str:
    """The row's opcode root as sasstext.base_opcode classifies it: a control row that can
    never transfer reads NOP."""
    t = text.strip()
    if t.startswith("@") and " " not in t:
        return ""
    return _base_opcode(t.rstrip(";"))


def _guard(text: str) -> str:
    """A row's own predicate (``@P0``, ``@!UP1``), or ""."""
    t = text.strip()
    return t.split(None, 1)[0] if t.startswith("@") else ""


@dataclass
class HangKit:
    """The registers hang mode owns: fresh address and stamp pairs (free at every row), a
    never-named uniform descriptor pair, entry-only slot-math scratch, and the scoreboard every
    store read-arms and every capture waits on.

    ``sites`` (a function that sets its warps' registers with USETMAXREG): no R is
    kept for the whole kernel. ``ra`` and ``rt`` are then the entry's pairs only, and every
    other stamp takes an address pair and a stamp pair dead at its own site (:func:`site_kit`),
    copies the record base from ``ur_base`` (setmaxnreg moves only R), and closes its store
    with a wait before the kernel may write them again."""
    ra: int
    rt: int
    ur_desc: int
    desc_off: int
    ur_base: int
    ur_t: int
    ur_one: int
    sb: int
    declared: int
    base: int
    #: a predicate no row names, holding "every active lane leaves" (VOTE.ALL) at a guarded
    #: EXIT; None when the function names all seven
    p: Optional[int] = None
    #: the arch the kit was chosen for (the occupancy in ``record``)
    arch: Optional[str] = None
    #: per-site registers: ``ra`` and ``rt`` serve the entry only
    sites: bool = False

    def _addr(self, off: int) -> str:
        return (f"desc[UR{self.ur_desc}][R{self.ra}.64{'+' + hex(off) if off else ''}]")

    def store(self, off: int, *, wide: bool = True, guard: str = "") -> str:
        """The STG of the stamp pair (or its low word) to record byte ``off``."""
        g = f"{guard} " if guard else ""
        return f"{g}STG.E{'.64' if wide else ''} {self._addr(off)}, R{self.rt}"

    def red_or(self, off: int, guard: str = "") -> str:
        """OR the stamp pair's low word into the lanes word at record byte ``off``."""
        g = f"{guard} " if guard else ""
        return f"{g}REDG.E.OR.STRONG.GPU {self._addr(off)}, R{self.rt}"

    def capture(self, guard: str = "") -> str:
        """The 64-bit clock into the stamp pair."""
        g = f"{guard} " if guard else ""
        return f"{g}CS2R R{self.rt}, SR_CLOCKLO"

    def record(self) -> dict:
        """The kit as data; ``raised`` names base -> declared (and warps per SM when the arch is
        known), None when the declaration did not grow."""
        raised = None
        if self.declared != self.base:
            raised = {"base": self.base, "declared": self.declared}
            if self.arch:
                wl = regcount_mod.register_warp_limit
                raised.update(warps_per_sm_before=wl(self.base, self.arch),
                              warps_per_sm_after=wl(self.declared, self.arch))
        out = {"address_pair": f"R{self.ra}", "stamp_pair": f"R{self.rt}",
               "descriptor": f"UR{self.ur_desc}", "descriptor_c0": hex(self.desc_off),
               "scoreboard": self.sb, "declared": self.declared, "base": self.base,
               "raised": raised, "exit_vote": None if self.p is None else f"P{self.p}"}
        if self.sites:
            # the pairs above are the entry's; every other stamp names its own
            out["per_site"] = True
        return out


def refuse_arch(arch: str) -> None:
    """Refuses ``ktime_arch`` on an arch hang capture cannot store on (sm_80/86/87/89). The ktime
    op asks before the build, whose GPU boot starts beside it, and a run's hang_snapshot dry run
    asks too, so neither boots a GPU or says a capture would run there.

    Every hang store names the descriptor pair, and no OR reduction there can (RED.E.OR
    takes no desc[URn]; REDG is not their opcode), so its word would read the assembler's
    default. ATOMG.E.OR.STRONG.GPU with desc[URd] assembles but is unbuilt and never run on
    silicon."""
    from .. import regplan as regplan_mod
    if regplan_mod.hidden_desc_arch(arch):
        raise KtimeError("ktime_arch",
                         f"hang capture ORs each leaving lane into its EXIT's lanes word with a "
                         f"reduction that names the kernel's memory descriptor, and on {arch} no "
                         f"reduction form names one (a global memory op there reads a descriptor "
                         f"pair its text does not print). Fix: capture 'detailed' or 'lifetime', "
                         f"or build for sm_90a or a Blackwell arch",
                         {"arch": arch, "reason": "hidden_descriptor"})


def choose_kit(facts, arch: str, register_mode: str, max_registers: Optional[int],
               desc_off: Optional[int], block_threads: int = 0, lv=None,
               forbid=None) -> HangKit:
    """Fresh R above the kernel's ceiling (a cubin declaring N uses R0..R(N-3)), never-named URs
    and the least-used scoreboard; a whole-kernel kit raises the declaration by 4
    (:func:`raise_note`).

    A function that sets its warps' registers with USETMAXREG gets a per-site kit
    instead (``sites``): a warp that gives registers back faults on an R above its new count, so
    no R may live from the entry to every EXIT, and an edit never raises such a kernel's count.
    ``lv`` is the function's liveness (``driver.planner.function_liveness``), which marks every R
    above a row's setmaxnreg ceiling busy at that row, and ``forbid`` the return-address
    registers (``regsite.sites.retaddr_busy``); ``ra`` and ``rt`` are then the entry's pairs.

    Refuses ``ktime_no_budget`` when the raised block cannot launch, the register policy
    (``no-change``) cannot take the growth, or a per-site kit finds no two pairs dead before
    row 0. A function calling a system routine keeps the kit in the registers the routine
    preserves (``sasstrace.slots.SYSCALL_KEPT_*``)."""
    from ...sasstrace import regs as sregs
    from ...sasstrace import slots as sslots
    from .. import driver as drv
    base = facts.regcount
    if not isinstance(base, int) or base < 3:
        raise KtimeError("ktime_no_budget",
                         "hang capture needs the cubin's declared register "
                         "count (EIATTR_REGCOUNT) to place fresh registers")
    # a kernel its own block cannot launch: nothing to capture
    drv.reglimits.refuse_unlaunchable(getattr(facts, "function", None) or "kernel",
                             base, block_threads, arch)
    setmax = [i for i, t in enumerate(facts.texts) if "USETMAXREG" in t]
    refuse_arch(arch)
    if desc_off is None:
        raise KtimeError("ktime_no_budget",
                         "hang capture stores through the kernel's memory descriptor "
                         "(desc[UR][R.64+imm]) and this kernel loads none (no LDCU.64 URn, "
                         "c[0x0][off] that a desc[URn] memory op uses)")
    with sslots.rw_classifier(arch) as (classify, _parse, _report):
        named = sslots.named_units(facts.texts, classify)
    syscalls = bool(getattr(facts, "syscalls", None))
    if setmax:
        # no R lives from the entry to every EXIT (site_kit); the entry's pairs are dead
        # before row 0, and the declaration never grows
        ra, rt = _entry_pairs(lv, forbid, base, setmax)
        declared = base
    else:
        ra, rt, declared = _fresh_registers(base, named, syscalls, arch, register_mode,
                                            max_registers, block_threads)
    ceiling = sregs.ur_ceiling(arch)
    used = set(named["UR"]) | {4, 5}
    lo, hi = sslots.SYSCALL_KEPT_UR if syscalls else (0, ceiling)
    free = [i for i in range(lo, min(hi, ceiling) + 1) if i not in used]
    try:
        ur_desc = sregs.take_aligned(free, 2, 2)
        ur_base = sregs.take_aligned(free, 2, 2)
        ur_t = sregs.take_one(free)
        ur_one = sregs.take_one(free)
    except Exception as e:                              # noqa: BLE001 — reworded
        band = (f" in UR{lo}..UR{min(hi, ceiling)}, the ones a call to a "
                f"system routine (printf, assert) keeps" if syscalls else "")
        raise KtimeError("ktime_no_budget",
                         f"hang capture needs 6 uniform registers the function never names (two "
                         f"even pairs, two singles, under UR{ceiling}){band}; {len(free)} are "
                         f"left: {e}") from e
    free_p = [i for i in range(7) if i not in named["P"]]
    return HangKit(ra=ra, rt=rt, ur_desc=ur_desc, desc_off=int(desc_off), ur_base=ur_base,
                   ur_t=ur_t, ur_one=ur_one, sb=drv.exitkit.least_set_scoreboard(facts),
                   declared=declared, base=base, p=max(free_p) if free_p else None, arch=arch,
                   sites=bool(setmax))


def _fresh_registers(base: int, named, syscalls: bool, arch: str, register_mode: str,
                     max_registers: Optional[int], block_threads: int) -> Tuple[int, int, int]:
    """(ra, rt, declared) of a whole-kernel kit: two pairs above every R the function names,
    and the declaration grown to hold them; refuses when the grown block cannot launch or the
    register policy cannot take the growth."""
    from ...sasstrace import slots as sslots
    top = max(base - 3, max(named["R"], default=-1))
    free_from = top + 1
    if syscalls:
        free_from = max(free_from, sslots.SYSCALL_KEPT_R_FROM)
    ra = -(-free_from // 2) * 2
    rt = ra + 2
    highest = rt + 1
    declared = max(base, highest + 3)
    need = (f"hang capture needs 4 registers no row names (an address pair and a stamp pair, "
            f"R{ra}..R{highest}): the declaration grows from {base} to {declared}")
    warps = regcount_mod.register_warp_limit
    too_big = (regcount_mod.block_register_limit(declared, block_threads, arch)
               if declared > base else None)
    if too_big:
        # field report: 128 -> 132 at 512 threads, and the launch failed
        raise KtimeError("ktime_no_budget",
                         f"{need}, and {too_big}, so the grown kernel would not launch. Fix: "
                         f"{regcount_mod.BLOCK_REGISTER_FIX}",
                         {"reason": "block_registers", "base": base, "declared": declared,
                          "block_threads": int(block_threads),
                          "max_block_registers": regcount_mod.max_block_registers(block_threads,
                                                                                 arch)})
    allowed = regcount_mod.register_ceiling(base, arch, register_mode, max_registers)
    if declared > allowed:
        # words only, never a retry in another mode: the occupancy is what is measured
        remedy = regcount_mod.register_remedy(base, declared, arch, register_mode, max_registers,
                                             block_threads)
        head, tail = "", " Fix: reduce the kernel's own register use"
        if remedy is not None:
            head, tail = regcount_mod.register_mode_fix(remedy) + " ", ""
        raise KtimeError(
            "ktime_no_budget",
            f"{head}{need}, and "
            f"register_mode={register_mode!r}"
            f"{f' with max_registers={max_registers}' if max_registers else ''} "
            f"allows {allowed} (warps per SM {warps(base, arch)} -> "
            f"{warps(declared, arch)}).{tail}",
            {"base": base, "declared": declared, "allowed": allowed,
             "register_mode": register_mode,
             **({"register_remedy": remedy} if remedy else {})})
    return ra, rt, declared


#: why a per-site stamp found no registers (the point's notes and ``layout.lost`` carry it, as a
#: reuse window's does)
SITE_LOST = ("this function sets its warps' registers with USETMAXREG, so hang capture keeps no "
             "register for the whole kernel and takes an address pair and a stamp pair at each "
             "stamp, and fewer than two even pairs are dead here under its setmaxnreg ceiling")


def _site_pairs(lv, forbid, base: int, row: int, pos: str) -> Optional[Tuple[int, int]]:
    """(address pair, stamp pair) for a stamp at ``pos`` ("before" or "after") of ``row``: the
    two lowest even pairs a row inserted there may write (``regsite.sites.dead_at``: dead, never
    a return address, never written by the rows just ahead) at or under R(base - 3), or None.
    The liveness marks every R above the row's setmaxnreg ceiling busy, and an edit never raises
    a USETMAXREG kernel's count, so the declaration bounds the rest."""
    from ...regsite import sites as rsites
    free = [r for r in rsites.dead_at(lv, row, pos, forbid=forbid) if r <= base - 3]
    a = rsites.pair_of(free)
    t = rsites.pair_of(free, skip={a, a + 1}) if a is not None else None
    return None if t is None else (a, t)


def _entry_pairs(lv, forbid, base: int, setmax: Sequence[int]) -> Tuple[int, int]:
    """The entry's pairs of a per-site kit, dead before row 0."""
    if lv is None:
        raise KtimeError("ktime_sched_verify",
                         "a hang capture of a USETMAXREG function chose its kit without the "
                         "function's liveness (driver bug)")
    got = _site_pairs(lv, forbid, base, 0, "before")
    if got is None:
        raise KtimeError("ktime_no_budget",
                         f"this function sets its warps' registers at run time (USETMAXREG, "
                         f"setmaxnreg, at {rows_list(list(setmax)[:4])}), so hang capture keeps "
                         f"no register for the whole kernel and takes two even pairs at each "
                         f"stamp, and before row 0 fewer than two are dead at or under "
                         f"R{base - 3} for the entry's",
                         {"reason": "setmaxnreg", "rows": list(setmax)[:16]})
    return got


def site_kit(kit: HangKit, lv, forbid, row: int, pos: str) -> Optional[HangKit]:
    """The kit one stamp at ``pos`` of ``row`` uses: ``kit`` itself when it keeps its registers
    for the whole kernel, else a copy with that site's pairs (:func:`_site_pairs`), or None when
    the site has none (the stamp is lost there)."""
    if not kit.sites:
        return kit
    got = _site_pairs(lv, forbid, kit.base, row, pos)
    return None if got is None else dataclasses.replace(kit, ra=got[0], rt=got[1])


def _site_head(kit: HangKit) -> list:
    """A per-site stamp's first rows: the record base copied from ``ur_base`` into the site's
    address pair; nothing for a whole-kernel kit, whose pair holds it from the entry."""
    if not kit.sites:
        return []
    return [(f"MOV R{kit.ra}, UR{kit.ur_base}", 2, None),
            (f"MOV R{kit.ra + 1}, UR{kit.ur_base + 1}", 2, None)]


def _site_close(kit: HangKit) -> list:
    """A per-site stamp's last row: the wait for its stores' reads, so no kernel row writes the
    site's registers while a store still reads them; nothing for a whole-kernel kit, whose next
    capture waits instead."""
    return [("NOP", 1, {"wait": 1 << kit.sb})] if kit.sites else []


def raise_note(kit: HangKit, arch: str) -> Optional[str]:
    """The warning naming the kit's register raise and its cost, or None; the build and the
    preview both carry it."""
    if kit.declared == kit.base:
        return None
    wl = regcount_mod.register_warp_limit
    blocks = regcount_mod.max_block_threads(kit.declared, arch)
    return (f"hang capture declares {kit.declared} registers (the kernel's own {kit.base}): "
            f"R{min(kit.ra, kit.rt)}..R{max(kit.ra + 1, kit.rt + 1)} hold the record address and "
            f"the stamp scratch; register-limited warps per SM {wl(kit.base, arch)} -> "
            f"{wl(kit.declared, arch)}, and blocks of at most {blocks} threads launch")


@dataclass
class HangLayout:
    """Where everything lives in a warp's record: ``meta_words`` u32 words, then the u64 clock
    slots (``offset``)."""
    points: List[Any]                      # the stamped body points, pid order
    slots: Dict[int, Tuple[int, ...]]      # pid -> (pre, post) | (one,)
    exit_slot: Dict[int, int]              # EXIT row -> slot
    exit_rows: Tuple[int, ...]
    words_per_warp: int                    # u32 words (meta + 2 per slot)
    meta_words: int                        # u32 words before the first slot
    entry_pid: Optional[int] = None
    exit_pids: Dict[int, int] = field(default_factory=dict)  # EXIT row -> pid
    left_word: Dict[int, int] = field(default_factory=dict)  # EXIT row -> meta word
    #: EXIT row -> why lanes leaving there may go uncounted; the build fills it
    uncounted: Dict[int, str] = field(default_factory=dict)
    #: threads per block: the lanes each warp launches, whatever its entry vote saw
    block_threads: Optional[int] = None
    #: pid -> the stamp roles placed per site, and the ones that could not be; a wait whose post
    #: is not placed at every site cannot tell a warp blocked in it from one past it
    stored: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    lost: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    #: The profiled sections as (first_pc, last_pc); a warp with no stamp past the
    #: entry is outside every profiled section or inside one at a row no timed point covers
    sections: Tuple[Tuple[str, str], ...] = ()
    #: the pcs of untimed points inside a section: a warp waiting there takes no stamp either
    sections_untimed: Tuple[str, ...] = ()
    #: the pcs of the body points the read-back budget left out (capture._fit_points): a warp
    #: spinning through one takes no stamp, so a record that stopped is not proof of a deadlock
    omitted: Tuple[str, ...] = ()

    def offset(self, slot: int) -> int:
        """Byte offset of clock slot ``slot`` in the record."""
        return 4 * self.meta_words + 8 * slot


def section_spans(selection) -> Tuple[Tuple[str, str], ...]:
    """The plan's profiled sections as ``(first_pc, last_pc)`` pairs."""
    recs = (selection or {}).get("sections") if isinstance(selection, dict) else None
    return tuple((str(r["first_pc"]), str(r["last_pc"])) for r in recs or ()
                 if isinstance(r, dict) and r.get("first_pc") and r.get("last_pc"))


def section_untimed(selection) -> Tuple[str, ...]:
    """The pcs of skipped points inside a profiled section."""
    sel = selection if isinstance(selection, dict) else {}
    spans = [(r.get("first_row"), r.get("last_row")) for r in sel.get("sections") or ()
             if isinstance(r, dict) and isinstance(r.get("first_row"), int)
             and isinstance(r.get("last_row"), int)]
    out = []
    for rec in sel.get("skipped") or ():
        row = rec.get("row") if isinstance(rec, dict) else None
        if (isinstance(row, int) and rec.get("pc") and rec.get("pc") not in out
                and any(lo <= row <= hi for lo, hi in spans)):
            out.append(str(rec["pc"]))
    return tuple(out)


def slot_width(q) -> int:
    """The u64 clock slots a body point takes in a warp's record: two (pre, post) or one."""
    return 2 if q.kind in PAIR_KINDS else 1


def _meta_words(n_exits: int) -> int:
    """The u32 words before the first clock slot: the fixed ones and one lanes word per EXIT (the
    same one REDG, and the analysis can say where lanes left), even so the u64 slots stay
    8-aligned."""
    meta = META_FIXED + n_exits
    return meta + meta % 2


def record_words(body_slots: int, n_exits: int) -> int:
    """A warp's record in u32 words for ``body_slots`` clock slots of body points and ``n_exits``
    EXITs, in 16-byte records: it depends on nothing else, which lets capture._fit_points count
    a fit instead of laying it out per point."""
    words = _meta_words(n_exits) + 2 * (GT_SLOT + 1 + body_slots + n_exits)
    return -(-words // 4) * 4


def plan_layout(points: Sequence[Any], facts, block=None, sections: Sequence[Tuple[str, str]] = (),
                sections_untimed: Sequence[str] = ()) -> HangLayout:
    body = sorted((q for q in points if q.kind not in ("entry", "exit")), key=lambda q: q.pid)
    slots: Dict[int, Tuple[int, ...]] = {}
    nxt = GT_SLOT + 1
    for q in body:
        width = slot_width(q)
        slots[q.pid] = tuple(range(nxt, nxt + width))
        nxt += width
    exit_rows = tuple(facts.exit_rows)
    exit_slot = {x: nxt + e for e, x in enumerate(exit_rows)}
    left_word = {x: META_FIXED + e for e, x in enumerate(exit_rows)}
    meta = _meta_words(len(exit_rows))
    words = record_words(nxt - GT_SLOT - 1, len(exit_rows))
    entry = next((q.pid for q in points if q.kind == "entry"), None)
    exits = {q.row: q.pid for q in points if q.kind == "exit"}
    threads = None
    if block is not None:
        bx, by, bz = (list(block) + [1, 1, 1])[:3]
        threads = int(bx) * int(by) * int(bz)
    return HangLayout(points=body, slots=slots, exit_slot=exit_slot, exit_rows=exit_rows,
                      words_per_warp=words, meta_words=meta, entry_pid=entry, exit_pids=exits,
                      left_word=left_word, block_threads=threads, sections=tuple(sections),
                      sections_untimed=tuple(sections_untimed))


def warps_per_cta(block) -> int:
    """Warps per block, its partial last warp counted."""
    bx, by, bz = (list(block) + [1, 1, 1])[:3]
    return -(-int(bx) * int(by) * int(bz) // 32)


def launched_lanes(slot: int, layout: HangLayout) -> Optional[int]:
    """The lanes warp ``slot`` launches (fewer only in a block's partial last warp); None
    without the block."""
    t = layout.block_threads
    if not t:
        return None
    per_block = -(-t // 32)
    n = min(32, t - 32 * (slot % per_block))
    return (1 << n) - 1


def _c(stall: int, *, wait: int = 0, wr: int = 7, rd: int = 7, yld: int = 0) -> dict:
    return {"stall": int(stall), "yield": yld, "wr_barrier": wr,
            "rd_barrier": rd, "wait_mask": wait}


def entry_rows(kit: HangKit, plan: KtimePlan, grid, block, param_slot: int,
               layout: HangLayout) -> List[dict]:
    """The pinned rows in front of row 0 (a SCHED row would let the scheduler re-derive user
    waits, which the identity gate refuses): slot math, descriptor, record address, the record's identity and the
    entry stamps. The entry clock is read last, so setup stays out of entry-relative times.

    The launched lanes are a vote before any branch, ORed in rather than stored: a warp the
    scheduler ran in two groups here would otherwise keep the last group's mask.

    A build narrowed to the CTAs that fit (``plan.warps.ctas``) gives a warp past them the
    direct mode's discard slot and spread (``direct_rows._filter_ur_rows``) in front of the slot
    multiply. Every hang store goes through this one record base, so such a warp writes only
    into the discard area."""
    ekit = epi.EpilogueKit(r_tmp=kit.rt, ur_base=kit.ur_base, ur_t=kit.ur_t, ur_one=kit.ur_one)
    sb, m = kit.sb, 1 << kit.sb
    rows = epi.slot_math_rows(ekit, plan, grid, block, param_slot, pin_wr=sb, lead=0)
    if plan.warps.ctas is not None:
        from ..direct_rows import _filter_ur_rows
        lo, hi = plan.warps.ctas
        wpb = warps_per_cta(block)
        rows = _filter_ur_rows(rows, ekit, [(lo * wpb, (hi - lo + 1) * wpb)], grid, block)
    r = epi._row
    rows += [
        r(f"LDCU.64 UR{kit.ur_desc}, c[0x0][{hex(kit.desc_off)}]",
          _c(epi.SETUP_SRC_STALL, wr=sb)),
        r(f"MOV R{kit.ra}, UR{kit.ur_base}", _c(2)),
        r(f"MOV R{kit.ra + 1}, UR{kit.ur_base + 1}", _c(4)),
        r(f"S2R R{kit.rt}, SR_VIRTUALSMID", _c(epi.SETUP_SRC_STALL, wr=sb)),
        r(kit.store(0, wide=False), _c(2, wait=m, rd=sb)),        # smid
        r(f"VOTE.ANY R{kit.rt}, PT, PT", _c(VOTE_RESULT_FLOOR, wait=m)),
        r(kit.red_or(4 * LAUNCHED_WORD), _c(2, rd=sb)),             # launched
        r(f"MOV R{kit.rt}, {hex(FLAG_ENTERED)}", _c(1, wait=m)),
        r(f"MOV R{kit.rt + 1}, UR{kit.ur_t}", _c(MOV_RESULT_FLOOR)),
        r(kit.store(8, wide=True), _c(2, rd=sb)),                 # flags + warp
        # high word first: a low-word wrap between the reads (a few ns per 4.3 s) is the one
        # tear left
        r(f"S2R R{kit.rt + 1}, SR_GLOBALTIMERHI",
          _c(epi.SETUP_SRC_STALL, wait=m, wr=sb)),
        r(f"S2R R{kit.rt}, SR_GLOBALTIMERLO", _c(epi.SETUP_SRC_STALL, wr=sb)),
        r(kit.store(layout.offset(GT_SLOT)), _c(2, wait=m, rd=sb)),
        r(kit.capture(), _c(CS2R64_FLOOR, wait=m)),
        r(kit.store(layout.offset(ENTRY_SLOT)), _c(2, rd=sb)),
    ]
    if kit.sites:
        # a per-site kit's entry pairs are the kernel's to write from row 0 on
        rows.append(r("NOP", _c(1, wait=m)))
    return rows


#: an EXIT's condition operand (EXIT_P: a predicate, maybe negated)
_EXIT_COND = re.compile(r"!?P[0-6T]")


def exit_specs(kit: HangKit, layout: HangLayout, x: int, e: int, guard: str,
               cond: str = "", count: bool = True) -> Tuple[str, str, list, List[str]]:
    """``(capture, store, tail, notes)`` for the EXIT at row ``x`` (index ``e``), in order:

    1. The clock, stored under the EXIT's guard: only a warp with lanes leaving stamps it.
    2. With ``count``: ``VOTE.ANY`` of the leaving lanes, ORed into this EXIT's lanes word (lanes
       of one warp may leave through one EXIT at different times; a VOTE is fixed-latency).
    3. The 1-based exit id when every active lane leaves: directly when unguarded, under
       ``VOTE.ALL`` when guarded. Display only: the verdict reads the lanes words.

    A conditional EXIT (``@!P0 EXIT P1``, sm_100a+) leaves on the guard and the operand: the
    count is the AND of both ballots, no exit id is written, and the stamp is stored under the
    guard alone, so it may fire when the operand keeps every lane in."""
    notes: List[str] = []
    cap = kit.capture()
    store = kit.store(layout.offset(layout.exit_slot[x]), guard=guard)
    wait = {"wait": 1 << kit.sb}
    # the guard's predicate as an operand; the votes run unguarded, over every active lane
    pred = guard[1:] if guard else "PT"
    rt = kit.rt
    tail: list = []
    if count and cond:
        # every active lane holds the same value, so every one may OR it in
        tail += [(f"VOTE.ANY R{rt}, PT, {pred}", 1, wait),
                 (f"VOTE.ANY R{rt + 1}, PT, {cond}", VOTE_RESULT_FLOOR, None),
                 (f"LOP3.LUT R{rt}, R{rt}, R{rt + 1}, RZ, 0xc0, !PT", LOP3_RESULT_FLOOR, None),
                 (kit.red_or(4 * layout.left_word[x]), STORE_RD_FLOOR, {"rd": kit.sb})]
    elif count:
        tail += [(f"VOTE.ANY R{rt}, PT, {pred}", VOTE_RESULT_FLOOR, wait),
                 (kit.red_or(4 * layout.left_word[x], guard=guard),
                  STORE_RD_FLOOR, {"rd": kit.sb})]
    if cond:
        notes.append(f"a conditional EXIT (operand {cond}): its lanes leave on the guard AND the "
                     f"operand" + (", so the count is the AND of both ballots" if count else "")
                     + "; no exit id (its vote tests one predicate)")
    elif not count:
        # an unknown operand: which lanes leave is unknown (emit_exits names it)
        pass
    elif not guard:
        tail += [(f"MOV R{rt}, {hex(e + 1)}", MOV_RESULT_FLOOR, wait),
                 (kit.store(4, wide=False), STORE_RD_FLOOR, {"rd": kit.sb})]
    elif kit.p is None:
        notes.append("no vector predicate is free to tell a whole-warp exit from a partial one: "
                     "this guarded EXIT stores its stamp"
                     + (" and its lane count" if count else "") + ", never the exit id")
    else:
        pk = f"@P{kit.p}"
        tail += [(f"VOTE.ALL R{kit.rt}, P{kit.p}, {pred}", VPRED_RAW_STALL, wait),
                 (f"{pk} MOV R{kit.rt}, {hex(e + 1)}", MOV_RESULT_FLOOR, None),
                 (kit.store(4, wide=False, guard=pk), STORE_RD_FLOOR, {"rd": kit.sb})]
    return cap, store, tail, notes


def point_sites(q, texts, branch_targets) -> Tuple[list, List[str]]:
    """``[(role, row, position)]`` for point ``q`` and the notes on what its shape lost:
    emit._emit_shape's bracket rules minus the wait-move (hang mode never touches a user wait)."""
    notes: List[str] = []
    if q.kind not in PAIR_KINDS:
        row = q.row
        if row in branch_targets:
            if _root(texts[row]) in _CF_ROOTS:
                notes.append("partial coverage: row is control flow AND a "
                             "branch target; taken entries skip the stamp")
                return [("one", row, "before")], notes
            notes.append("capture after the target row (the slot before "
                         "it is skipped by inbound branches)")
            return [("one", row, "after")], notes
        return [("one", row, "before")], notes
    if q.span and q.post_rows:
        head = q.span[0]
        if head in branch_targets:
            notes.append("partial coverage: the first try is a branch "
                         "target; taken entries skip the pre stamp")
        return ([("pre", head, "before")] + [("post", r, "after") for r in q.post_rows]), notes
    if q.span:
        head, back = q.span
        return [("pre", head, "before"), ("post", back, "after")], notes
    x = q.row
    if _root(texts[x]) in _CF_ROOTS:
        notes.append(f"the waiter is control flow ({_root(texts[x])}): pre stamp only")
        if x in branch_targets:
            notes.append("and a branch target: taken entries skip it")
        return [("pre", x, "before")], notes
    if x in branch_targets:
        notes.append("the waiter is a branch target: post stamp only")
        return [("post", x, "after")], notes
    return [("pre", x, "before"), ("post", x, "after")], notes


def emit_points(em, kit: HangKit, layout: HangLayout, facts, lv=None,
                forbid=None) -> Dict[int, dict]:
    """Place every body point's stamps in row order -> ``{pid: {stored, lost, notes}}``. A
    per-site kit (``kit.sites``) reads each site's registers from ``lv`` and ``forbid``
    (:func:`site_kit`); a site with none loses its stamp."""
    branch_targets = facts.branch_target_rows()
    out: Dict[int, dict] = {}
    order = sorted(layout.points, key=lambda q: ((q.span[0] if q.span else q.row), q.pid))
    for q in order:
        sites, notes = point_sites(q, facts.texts, branch_targets)
        slot = layout.slots[q.pid]
        stored, lost = [], []
        pp = PlannedPoint(point=q, home=None)
        for role, row, pos in sites:
            s = slot[0] if role in ("pre", "one") else slot[-1]
            sk = site_kit(kit, lv, forbid, row, pos)
            if sk is None:
                lost.append(role)
                notes.append(f"{role} stamp at {facts.origin(row)} ({pos}) not stored: "
                             f"{SITE_LOST}")
                continue
            placed = em.emit_hang_capture(row, pos, sk.capture(), sk.store(layout.offset(s)),
                                          sk.sb, pp=pp, floor=CS2R64_FLOOR,
                                          bar_post=(q.kind == "bar" and role == "post"),
                                          head=_site_head(sk), tail=_site_close(sk))
            if placed is None:
                lost.append(role)
                notes.append(f"{role} stamp at {facts.origin(row)} ({pos}) "
                             f"not stored: a reuse window is live there")
            else:
                stored.append(role)
        if (q.kind in WAIT_KINDS and stored == ["post"]
                and [role for role, _r, _p in sites] == ["post"]):
            # said only once the stamp is in
            notes.append(branch_target_note(branch_target_cause(q.kind, facts.texts[q.row]),
                                            q.nop_fix))
        layout.stored[q.pid], layout.lost[q.pid] = tuple(stored), tuple(lost)
        out[q.pid] = {"stored": stored, "lost": lost, "notes": notes,
                      "perturbation": pp.perturbation}
    return out


def _exit_operands(text: str) -> str:
    """What an EXIT row names after its opcode (nvdisasm prints EXIT_P's predicate only when it
    is not PT), or ""."""
    t = text.strip()
    g = _guard(t)
    if g:
        t = t[len(g):].strip()
    return t.split(None, 1)[1].strip() if " " in t else ""


def emit_exits(em, kit: HangKit, layout: HangLayout, facts, lv=None,
               forbid=None) -> Dict[int, dict]:
    """Every EXIT's stamp, lane count and exit id, in front of it; fills ``layout.uncounted``.
    A per-site kit takes each EXIT's registers there (:func:`site_kit`).

    The guard law: a guarded EXIT's rows read a predicate the kernel often writes right before
    it, and the scheduler of record asks 13 to 15 cycles (GUARD_READ_FLOOR). With a stall gift
    an ``@P0 CS2R`` one cycle after its ISETP stamped an EXIT no lane took on B300
    (tests/kernels/hang_lanes.cu). So these rows take no gift, the first reads no predicate, the
    first guard read is CS2R64_FLOOR later, and the first row waits on what the EXIT waits on."""
    targets = facts.branch_target_rows()
    out = {}
    for e, x in enumerate(layout.exit_rows):
        text = facts.texts[x]
        guard = _guard(text)
        operands = _exit_operands(text)
        cond = operands if _EXIT_COND.fullmatch(operands) else ""
        known = cond == operands
        sk = site_kit(kit, lv, forbid, x, "before")
        if sk is None:
            layout.uncounted[x] = ("its stamp and lane count could not be placed: no two "
                                   "register pairs are dead in front of it under its "
                                   "setmaxnreg ceiling, so lanes that leave there are not "
                                   "counted")
            out[x] = {"stored": False, "counted": False, "notes": [f"not stored: {SITE_LOST}"]}
            continue
        cap, store, tail, notes = exit_specs(sk, layout, x, e, guard, cond=cond, count=known)
        reads_pred = bool(guard or cond)
        placed = em.emit_hang_capture(x, "before", cap, store, sk.sb,
                                      tail=list(tail) + _site_close(sk), head=_site_head(sk),
                                      floor=CS2R64_FLOOR, wait=facts.ctrl[x][4] if reads_pred
                                      else 0, max_gift=0 if reads_pred else None)
        if placed is None:
            notes.append("not stored: a reuse window is live in front of it")
            layout.uncounted[x] = ("its stamp and lane count could not be placed (a reuse "
                                   "window): lanes that leave there are not counted")
        elif not known:
            notes.append(f"the EXIT names an operand this capture does not know "
                         f"({operands}): its leaving lanes are not counted")
            layout.uncounted[x] = (f"it names an unknown operand ({operands}): "
                                   f"lanes that leave there are not counted")
        if x in targets:
            notes.append("the EXIT is a branch target: lanes that branch "
                         "straight to it skip its stamp and its lane count")
            layout.uncounted.setdefault(x, "a branch target: lanes that branch "
                                           "straight to it are not counted")
        out[x] = {"stored": placed is not None,
                  "counted": placed is not None and known, "notes": notes}
    return out

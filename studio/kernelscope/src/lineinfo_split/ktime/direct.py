"""``capture_mode: "direct"``: each stamp is stored the moment it is taken (docs/KTIME_PLAN.md D17).

Detailed capture keeps stamps in registers free to every EXIT, which a kernel at its
register cap does not have. Direct capture reads each stamp into a register dead around
its own rows, stores it at once, and waits on the store's read barrier before the kernel
may write that register again. Everything rides one shard; a point with no such window is
left out by name.

The record address is warp-uniform and made once at entry: in an R pair free at every
row, else a UR pair copied into a dead R pair per run of points, else rebuilt per point.
A wait's pre and post stamps are held (both stores after the post stamp, nothing of ours
between them) where one register allows, else split. The scoreboard is one no kernel
event holds at the site and no DEPBAR names. Planning is one pass in row order. A wait's
producer stamp (D4.6) is a CS2R behind its producer, held in a free register to the wait's
post store (D17 THE HELD PRODUCER STAMP).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .direct_rows import (  # noqa: F401 - re-exported: direct is the public seam
    ABLATE_ENV, ADDR_R, ADDR_REBUILD, ADDR_UR, DEFAULT_FLOOR, DESC_ARCHES, FILTER_UP,
    KNOWN_KINDS, LOG_PROD_BIT, LOG_ROLE_BIT, RESULT_FLOOR, SRC_STALL, STORE_STALL,
    VARIANT_HELD, VARIANT_SINGLE, VARIANT_SPLIT, DirectContext, _filter_ur_rows,
    _pid_reg, _root, _slot_chain, _store_lanes, _units, ablate,
    ablate_specs, copy_rows, entry_rows, log_prod_tag, log_rows, log_tag, min_row, path_gate, pin,
    prod_capture, prod_log_rows, prod_store,
    rebuild_rows, record, record_order, row_edges, site_specs, specs_for, spill_of,
    spill_rows, store_row, tail_of, wait_of, wait_row,
)
from .direct_size import (  # noqa: F401 - re-exported: direct is the public seam
    DISCARD_LINE, FIT_KEYS, LOG_K_MAX, LOG_K_MIN, LOG_OVERFLOWS,
    SIZE_KEYS, _align, _launch,
    budget_for_log_k, discard_extra_slots, discard_spread, dual_words, fixed_words,
    largest_log_k, layout_words, least_words, log_k_for, log_k_why, log_words, plan_log_k,
    record_bytes, record_bytes_bound, record_bytes_lower, refit_log_k, size_record,
)
from .model import (Home, KtimeError, LATENCY_EXPOSED, PlannedPoint, SHAPE_SINGLE, STORAGE_STORE,
                    META_WORDS, WAIT_KINDS, branch_target_cause, branch_target_note, row_ref)
# The dead-register query moved to regsite/, which SASS trace shares; its old names stay bound
# here for ktime's callers and tests. PRIOR_WRITES is not rebound: site_busy reads
# regsite.sites.PRIOR_WRITES, so a copy here would be a second value that changes nothing.
from ..regsite.sites import (  # noqa: F401 - re-exported: direct is the public seam
    COLLECTIVE_ROOTS, Site as _Site, dead_words, depbar_indices, forbid_at as _forbid,
    pair_of as _pair_of, retaddr_busy, reuse_blocked, sb_live, site_busy, stops_walk,
    unit_bit as _bit, units_bits as _units_bits,
)
# D19's per-plan spill state moved to regsite/spill.py, which SASS trace's dead profile shares.
from ..regsite.spill import SpillPlan  # noqa: F401 - re-exported: DirectPlan.spill holds one

# Blackwell: global stores read no hidden descriptor, and the stall floors were asked there.
DIRECT_ARCHES = ("sm_100a", "sm_103a", "sm_120a")

# Plan a pair held where one register allows (False: every pair split; an A/B hook).
HELD_PAIRS = True
# The wide store of a held pair (False or KTIME_DIRECT_ABLATE=nowide: two STG.E).
WIDE_HELD = True


@dataclass
class DirectPlan:
    """What every direct point of a shard shares: where the record address lives, the
    descriptor pair, the entry setup's scratch and scoreboard, and the report's counts."""
    record: str
    unit: Optional[int] = None  # R or UR index of the address pair
    desc: Optional[int] = None  # a UR pair loaded at entry
    entry_sb: Optional[int] = None
    entry_r: Tuple[int, ...] = ()
    entry_ur: Tuple[int, ...] = ()
    copies: int = 0  # MOV pairs the points insert
    wide: int = 0  # held pairs in one STG.E.64
    shared: int = 0  # points sharing a kernel scoreboard index, and those waiting early
    shared_early: int = 0
    rebuilds: int = 0
    sites: int = 0
    plan_ms: float = 0.0
    why_rebuild: Optional[str] = None
    not_timed: List[dict] = field(default_factory=list)
    # PHASE 2 (loops "immediate"): {"K", "count_word", "base_word", "counter"} of the firing
    # log, or None (``log_why`` says why loop points keep their last firing).
    log: Optional[dict] = None
    log_why: Optional[str] = None
    log_points: int = 0
    fixed_points: int = 0
    log_fallback: List[dict] = field(default_factory=list)
    # ((first warp, warps), ...) of a warp range, in slot order. The entry setup points an
    # in-range warp's record at its slot and every other warp's at the discard slot.
    filter: Optional[Tuple[Tuple[int, int], ...]] = None
    # Planning only: the late-wait queue and each store site's copy-cache tag.
    late_q: Optional[list] = None
    copy_tags: Optional[dict] = None
    # What loop_busy reads: (first slot, last slot, unit bits) of every register a site holds and
    # of the ones bound at every row (the kit's, the loop clocks' own), and the per-row
    # return-address units (None: no CALL).
    claims: Tuple[Tuple[int, int, int], ...] = ()
    forbid: Optional[list] = None
    dual: bool = False  # D18: warps outside the ranges run the original; slot 0 past region L
    # D19 (regsite/spill.py): keep-outs, frame slots, and whether it places (``on``) or only
    # names what it would place; None: the build had no frame to read.
    spill: Optional["SpillPlan"] = None

    def summary(self) -> dict:
        urs = []
        if self.record == ADDR_UR and self.unit is not None:
            urs += [f"UR{self.unit}", f"UR{self.unit + 1}"]
        if self.desc is not None:
            urs += [f"UR{self.desc}", f"UR{self.desc + 1}"]
        out = {"record": self.record, "urs": urs,
               "copies": self.copies, "rebuilds": self.rebuilds,
               "wide": self.wide,
               "shared_sb": self.shared, "shared_sb_early": self.shared_early,
               "sites": self.sites, "plan_ms": round(self.plan_ms, 1),
               "fixed_points": self.fixed_points,
               "not_timed": len(self.not_timed)}
        if self.record == ADDR_R and self.unit is not None:
            out["r_pair"] = f"R{self.unit}"
        if self.why_rebuild:
            out["why_rebuild"] = self.why_rebuild
        if self.filter is not None:
            n = sum(c for _f, c in self.filter)
            out["filter"] = {"ranges": [[f, f + c - 1] for f, c in self.filter],
                             "warps": n,
                             "discard_slot": n, "discard_spread": discard_spread()}
        if self.log is not None:
            out["log"] = {"K": self.log["K"],
                          "overflow": self.log.get("overflow", "ring"),
                          "count_word": self.log["count_word"],
                          "base_word": self.log["base_word"],
                          "counter": f"UR{self.log['counter']}",
                          "points": self.log_points,
                          "fallback": list(self.log_fallback)[:64]}
        elif self.log_why:
            out["log"] = None
            out["log_why"] = self.log_why
        if self.spill is not None and self.spill.on:
            out["spill"] = self.spill.summary()
        return out


def extra_dims(grid, block) -> int:
    """Scratch a rebuild needs beyond Rt, Rc and the pair: one per extra dimension."""
    _gx, gy, gz, _bx, by, bz, _ = _launch(grid, block)
    return int(by * bz > 1) + int(bz > 1) + int(gy * gz > 1) + int(gz > 1)


def filter_why(warps) -> Optional[str]:
    """Why direct capture cannot honour this warp filter, or None: the slot must be known
    before the exit block."""
    if warps is None:
        return None
    if warps.counted:
        return ("warps.max_warps hands out slots at the exit block (an "
                "atomic), and a direct store happens before any warp gets "
                "there")
    if warps.tail_ctas is not None:
        return "a head-and-tail CTA range is not supported yet"
    if warps.warp_in_cta is not None:
        return "warps.warp_in_cta is not supported yet"
    return None


def filter_of(warps, grid, block) -> Optional[Tuple[Tuple[int, int], ...]]:
    """((first warp, warps), ...) of a warp range in slot order, or None."""
    if warps is None:
        return None
    segs = warps.segments(_launch(grid, block)[6])
    return tuple((int(f), int(n)) for f, n in segs) if segs else None


def post_reruns(st: List[_Site], succ, branch_targets,
                landing_from: Optional[Dict[int, frozenset]] = None
                ) -> Optional[Tuple[int, int]]:
    """(post row, branch row) when a pair's post can run again without its pre: a
    branch from behind the post lands on the pre's row and skips the pre stamp (a TRYWAIT
    heading its own timeout loop), so a log would hold pre, post, post. None when no path
    does. ``landing_from[h]``: rows whose branch edge lands on h."""
    pres = [x for x in st if x.role == "pre" and x.pos == "before"]
    posts = [x for x in st if x.role == "post"]
    if succ is None or not pres or not posts or pres[0].row not in branch_targets:
        return None
    h = pres[0].row
    n = len(succ)
    for p in posts:
        seen = set()
        todo = [p.row + 1 if p.pos == "after" else p.row]
        while todo:
            x = todo.pop()
            if x >= n or x in seen:
                continue
            seen.add(x)
            for y in succ[x]:
                if y == h:
                    branch = (x in landing_from.get(h, ()) if landing_from is not None
                              else x != h - 1)
                    if branch:
                        return p.row, x  # a branch in: past the pre
                    continue  # the fall-through runs the pre
                todo.append(y)
    return None


def sites(point, texts, branch_targets) -> Tuple[List[_Site], List[str]]:
    """Where a point's stamps go: hang mode's placement (direct never moves a user wait)."""
    from . import hang
    raw, notes = hang.point_sites(point, texts, branch_targets)
    return [_Site(role, row, pos) for role, row, pos in raw], notes


class _Claims:
    """Units direct points hold over a range of slots; a claim's ``tag`` lets a cached copy
    reuse its own claims."""

    def __init__(self):
        self.held: List[Tuple[int, int, int, object]] = []
        self.past: List[Tuple[int, int, int, object]] = []

    def prune(self, floor: int) -> None:
        """Set claims ending before ``floor`` aside: the pass is in row order."""
        if len(self.held) > 64:
            self.past += [c for c in self.held if c[1] < floor]
            self.held = [c for c in self.held if c[1] >= floor]

    def busy(self, lo: int, hi: int, skip=None) -> int:
        bits = 0
        for a, b, m, tag in self.held:
            if a <= hi and lo <= b and (skip is None or tag != skip):
                bits |= m
        return bits

    def add(self, lo: int, hi: int, bits: int, tag=None) -> None:
        if bits:
            self.held.append((lo, hi, bits, tag))


def plan_record(fl, *, bound: int, arch: str, n_extra: int = 0) -> DirectPlan:
    """Where the record address lives for the whole function (R pair, else UR pair, else
    per-point rebuild), plus the descriptor pair on DESC_ARCHES. A home whose entry setup's
    scratch is not dead at row 0 falls to the next."""
    every = fl._all_busy | bound
    order = record_order()
    ur_free = fl.free_units("UR", every)
    desc = _pair_of(ur_free) if arch in DESC_ARCHES else None
    dbits = (_bit(fl, "UR", desc) | _bit(fl, "UR", desc + 1)) if desc is not None else 0
    why = "no even R or UR pair is untouched at every row"
    if ADDR_R in order:
        r_pair = _pair_of(fl.free_units("R", every))
        if r_pair is not None:
            held = dbits | _bit(fl, "R", r_pair) | _bit(fl, "R", r_pair + 1)
            rs = fl.free_units("R", fl.busy_at(0) | bound | held)
            if len(rs) >= 2 + n_extra:
                return DirectPlan(record=ADDR_R, unit=r_pair, desc=desc,
                                  entry_r=tuple(rs[:2 + n_extra]))
            why = "too few registers are dead at row 0 for the R pair's setup"
    if ADDR_UR in order:
        u = _pair_of(ur_free, skip={desc, desc + 1} if desc is not None else ())
        if u is not None:
            held = dbits | _bit(fl, "UR", u) | _bit(fl, "UR", u + 1)
            busy0 = fl.busy_at(0) | bound | held
            rs = fl.free_units("R", busy0)
            urs = fl.free_units("UR", busy0)
            if rs and len(urs) >= 2:
                return DirectPlan(record=ADDR_UR, unit=u, desc=desc,
                                  entry_r=tuple(rs[:3]),
                                  entry_ur=tuple(urs[:2]))
            why = "too few registers are dead at row 0 for the UR pair's setup"
    return DirectPlan(record=ADDR_REBUILD, desc=desc,
                      why_rebuild=why + ", so every point rebuilds the "
                                        "record address")


def held_bits(fl, dp: DirectPlan) -> int:
    bits = 0
    if dp.record == ADDR_R:
        bits |= _bit(fl, "R", dp.unit) | _bit(fl, "R", dp.unit + 1)
    elif dp.record == ADDR_UR:
        bits |= _bit(fl, "UR", dp.unit) | _bit(fl, "UR", dp.unit + 1)
    if dp.desc is not None:
        bits |= _bit(fl, "UR", dp.desc) | _bit(fl, "UR", dp.desc + 1)
    return bits


def record_names(fl, bound_units, *, arch: str, grid, block) -> set:
    """The uniform registers the record address, the descriptor and their entry setup take, which
    a loop clock (D8) leaves alone: ``plan_record`` still picks them once the clocks are bound."""
    dp = plan_record(fl, bound=_units_bits(fl, bound_units), arch=arch,
                     n_extra=extra_dims(grid, block))
    pairs = [u for u in (dp.unit if dp.record == ADDR_UR else None, dp.desc) if u is not None]
    return {f"UR{u}" for p in pairs for u in (p, p + 1)} | {f"UR{u}" for u in dp.entry_ur}


def loop_busy(fl, dp: DirectPlan, site: _Site, first: bool = False) -> int:
    """The units a loop clock's rows at ``site`` may not write: the kernel's own, the record
    address, and each register a direct site holds at that slot. ``first``: the rows run before
    every direct site of the slot, so only a register taken in an earlier one counts."""
    bits = site_busy(fl, site, dp.forbid or ()) | held_bits(fl, dp)
    for lo, hi, held in dp.claims:
        if lo < site.slot + (not first) and site.slot <= hi:
            bits |= held
    return bits


def place_loop_stores(fl, dp: DirectPlan, lp, scoreboards, ctrl, *, grid, block) -> Optional[str]:
    """THE LOOP STORE (D17): the registers and the scoreboard index of loop ``lp``'s store at
    each of its ends, into ``lp.stores``. -> why there is none. ``scoreboards``:
    ``kernel_scoreboards(facts)``; ``ctrl``: the kernel's control words, which ``plan_points``
    left on its own liveness record and a build's may be another."""
    fl.direct_ctrl = ctrl
    live, banned = scoreboards
    stores = []
    for row, pos in lp.ends:
        site = _Site("one", row, pos)
        sb = _pick_sb([live[pos == "after"][row]], banned)
        if sb is None:
            sb = _shared_sb(fl, site, banned)
        if sb is None:
            return (f"every scoreboard index may hold a kernel event at {row_ref(row)} ({pos}), "
                    f"where it stores its words, and a DEPBAR counts every one")
        busy = loop_busy(fl, dp, site)
        addr, data = _address(fl, site, busy, _Claims(), {}, dp, extra_dims(grid, block),
                              need_data=len(lp.words()))
        if addr is None:
            return f"its words have no room where it ends: {data}"
        desc = None
        if dp.desc is None and fl.arch in DESC_ARCHES:
            desc = _desc_pair(fl, busy, addr, data)
            if desc is None:
                return (f"no even UR pair is dead at {row_ref(row)} ({pos}) for the memory "
                        f"descriptor of its store")
        stores.append({"row": row, "pos": pos, "sb": sb, "site": dict(addr, desc=desc),
                       "data": tuple(data[:len(lp.words())])})
    lp.stores = tuple(stores)
    return None


def plan_points(points, fl, *, arch: str, grid, block, texts, ctrl, succ,
                branch_targets, warps=None, bound_units=(),
                avoid_sb: Iterable[int] = (), first_word: int = 0,
                live=None, depbar=None, retaddr=None, log_k=None,
                log_why=None, log_overflow: str = "ring",
                multi_rows: frozenset = frozenset(), dual: bool = False,
                landing_from: Optional[Dict[int, frozenset]] = None,
                spill=None, spill_on: bool = False):
    """Place every non-exit point as direct stores in one pass in row order.
    -> (planned, [(pid, why)] left out, clock words taken, DirectPlan).

    ``spill`` (``spill.SpillFacts``, D19): with ``spill_on`` a site short of dead registers
    spills live ones; without it, a point refused for registers names what ``spill: true``
    would spill there. None: neither."""
    t0 = time.perf_counter()
    if arch not in DIRECT_ARCHES:
        raise KtimeError(
            "ktime_arch",
            f"capture_mode 'direct' builds for {', '.join(DIRECT_ARCHES)} "
            f"only (got {arch}): its stall floors were asked of the "
            f"scheduler of record there, and a global store on an older arch "
            f"reads a descriptor its text does not print. Fix: capture_mode "
            f"'detailed'", {"arch": arch})
    why = filter_why(warps)
    if why is not None:
        raise KtimeError("ktime_selection",
                         f"capture_mode 'direct': {why}. Fix: drop 'warps' "
                         f"(or readback_bytes, when the buffer is the "
                         f"reason), or capture_mode 'detailed'",
                         {"warps": warps.request() if warps else None})
    if live is None:
        live = sb_live(texts, ctrl, succ)
    if live is None:
        raise KtimeError(
            "ktime_cfg_unresolved",
            "capture_mode 'direct': the control flow is incomplete, so no "
            "scoreboard index is proven free of kernel events at a store")
    before, after = live
    banned_sb = (set(depbar) if depbar is not None else depbar_indices(texts)) \
        | {int(i) for i in avoid_sb}
    bound = _units_bits(fl, bound_units)
    fl.direct_forbid = retaddr_busy(fl, retaddr) if retaddr else None
    fl.direct_ctrl = ctrl
    from .points import _with_index_tails
    fl.direct_tails = _with_index_tails(None, texts) or {}   # late_wait stops at each
    dp = plan_record(fl, bound=bound, arch=arch, n_extra=extra_dims(grid, block))
    if dp.record != ADDR_REBUILD or dp.desc is not None:
        dp.entry_sb = _pick_sb([before[0]], banned_sb)
        if dp.entry_sb is None:
            dp = DirectPlan(record=ADDR_REBUILD,
                            why_rebuild="no scoreboard index is free at row 0 "
                                        "for the entry setup")
    dp.filter = filter_of(warps, grid, block)
    # D18: the entry setup and stamp run in every warp, so the cap and discard spread stay.
    dp.dual = bool(dual)
    if dp.filter is not None and dp.record == ADDR_REBUILD:
        raise KtimeError(
            "ktime_selection",
            f"capture_mode 'direct': a warp range (warps.ctas, warp_ranges or "
            f"cta_ranges) needs the record "
            f"address set once at entry (an R or UR pair free for the whole "
            f"kernel), and this kernel rebuilds it at every point "
            f"({dp.why_rebuild or 'no pair is free'}): the per-point "
            f"rebuild cannot route a warp outside the range yet. Fix: drop "
            f"'warps', or capture_mode 'detailed'",
            {"warps": warps.request(), "record": dp.record})
    bound |= held_bits(fl, dp)
    if spill is not None:
        from ..regsite import spill as spill_mod
        if spill_on and not spill.windows_read:
            raise KtimeError("ktime_sched_verify",
                             "capture_mode 'direct': the spill was asked for "
                             "without the waived pairs' windows (driver bug)")
        forbid = fl.direct_forbid
        dp.spill = SpillPlan(
            lambda: spill_mod.keep_out(fl, spill, ctrl=ctrl, live=live,
                                       banned=banned_sb, succ=succ,
                                       forbid=forbid),
            book=spill_mod.Book(), on=bool(spill_on), frame=spill.frame)
    elif spill_on:
        raise KtimeError("ktime_sched_verify",
                         "capture_mode 'direct': the spill was asked for "
                         "without the kernel's frame (driver bug)")
    log = None
    if log_k is None and log_why:
        dp.log_why = log_why
    elif log_k is not None:
        cands = fl.free_units("UR", fl._all_busy | bound)
        if cands:
            log = {"K": int(log_k), "counter": cands[-1],
                   "overflow": log_overflow}
            bound |= _bit(fl, "UR", log["counter"])
        else:
            dp.log_why = ("no uniform register is untouched from the entry to "
                          "every EXIT for the firing counter: loop points keep "
                          "their last firing")
    claims = _Claims()
    cache: Dict[int, Tuple[int, int, int]] = {}  # block -> (pair, copy slot, last slot)
    n_extra = extra_dims(grid, block)
    planned: List[PlannedPoint] = []
    left: List[Tuple[int, str]] = []
    word = int(first_word)
    order = sorted((q for q in points if q.kind != "exit"),
                   key=lambda p: ((p.span[0] if p.span else p.row), p.pid))
    abl = ablate()
    dp.late_q = []
    dp.copy_tags = {}
    shared_fin = []
    branch_lost: List[PlannedPoint] = []  # lone post stamps at a branch target, noted below
    prod_next = 0  # planned[:prod_next] had their held producer stamps planned
    for q in order:
        if q.kind != "entry" and (
                ("only=loop" in abl and q.loop_header is None)
                or ("only=straight" in abl and q.loop_header is not None)):
            left.append((q.pid, f"{ABLATE_ENV}: "
                                f"{'only=loop' if 'only=loop' in abl else 'only=straight'}"))
            continue
        st, notes = sites(q, texts, branch_targets)
        if st:
            first = min(st, key=lambda x: x.slot)
            blk0 = 2 * fl.cfg.blocks[fl.cfg.block_of[first.row]][0]
            # Earlier blocks' points hold their registers: plan their late waits first, then
            # their producer stamps, before their claims are pruned.
            _flush_late(fl, dp, claims, blk0)
            prod_next = _producers_before(fl, planned, prod_next, blk0, claims, cache,
                                          bound)
            claims.prune(blk0)
        # A point failing part way leaves no trace: its copies are never emitted.
        saved = _snapshot(cache, claims, dp)
        got, why = None, None
        # A point that can fire more than once per warp (in a loop, or a callee several CALLs
        # reach) goes to the log.
        in_loop = log is not None and (
            q.loop_header is not None
            or any(s.row in multi_rows for s in st))
        rerun = (post_reruns(st, succ, branch_targets, landing_from)
                 if in_loop and q.kind in WAIT_KINDS else None)
        if rerun is not None:
            # the log would pair the pre with the first try only.
            why = (f"its post at {row_ref(rerun[0])} runs again without its "
                   f"pre (the branch at {row_ref(rerun[1])} re-enters past the "
                   f"pre stamp: a wait that retries in its own loop), so the "
                   f"log would time the first try only")
            dp.log_fallback.append({"pid": q.pid, "kind": q.kind, "row": q.row,
                                    "why": why})
            notes = list(notes) + [f"direct loop log: {why}; this point keeps "
                                   f"its last firing"]
            in_loop = False
        if in_loop:
            got, why = _place_point(fl, q, st, before, after, banned_sb,
                                    bound, claims, cache, dp, n_extra, log=log)
            if got is None:
                rollback(cache, claims, dp, saved)
                dp.log_fallback.append({"pid": q.pid, "kind": q.kind,
                                        "row": q.row, "why": why})
                notes = list(notes) + [
                    f"direct loop log: {why}; this point keeps its last "
                    f"firing"]
                saved = _snapshot(cache, claims, dp)
        if got is None:
            got, why = _place_point(fl, q, st, before, after, banned_sb, bound,
                                    claims, cache, dp, n_extra)
        if got is None:
            rollback(cache, claims, dp, saved)
            left.append((q.pid, why))
            dp.not_timed.append({"pid": q.pid, "kind": q.kind, "row": q.row,
                                 "why": why})
            continue
        variant, regs, sb = got
        dp.sites += len(st)
        pp = PlannedPoint(point=q)
        homes: Dict[str, Home] = {}
        for s in st:
            if s.role in homes:
                continue
            h = Home(storage=STORAGE_STORE,
                     regs=(f"R{regs['data'][s.role]}",), slots=(word,))
            word += 1
            homes[s.role] = h
        info = {"variant": variant, "sb": sb,
                "sites": [(s.role, s.row, s.pos) for s in st],
                "regs": regs, "notes": list(notes)}
        if not regs.get("log"):
            dp.fixed_points += 1
        if regs.get("log"):
            info["log"] = True
            dp.log_points += 1
            info["notes"].append(
                "direct loop log: every firing of this point goes to the "
                "warp's firing log (its own word is not written)")
        if regs.get("shared") is not None:
            shared_fin.append((info, regs, sb))
        nspill = sum(len(x.get("spill") or ()) for x in regs.get("sites") or ())
        if nspill:
            info["notes"].append(
                f"direct: {nspill} register(s) spilled to the stack with "
                f"STL/LDL around its stamps (D19): the measured interval "
                f"includes the spill rows between its two clocks")
        for h in homes.values():
            h.store = info
        if "pre" in homes and "post" in homes:
            pp.home_pre, pp.home = homes["pre"], homes["post"]
        else:
            pp.home = next(iter(homes.values()))
            if q.shape != SHAPE_SINGLE:
                pp.shape = SHAPE_SINGLE
            if q.kind in WAIT_KINDS:
                # hang.point_sites keeps a wait's post alone only at a branch target,
                # and its pre alone only at a control-flow waiter.
                post = "post" in homes
                pp.wait_lost = (branch_target_cause(q.kind, texts[q.row]) if post
                                else "control_flow")
                pp.wait_stamp = "after" if post else "before"
                if post:
                    branch_lost.append(pp)
        planned.append(pp)
    _flush_late(fl, dp, claims)
    _producers_before(fl, planned, prod_next, None, claims, cache, bound)
    _branch_target_notes(branch_lost)
    dp.late_q = dp.copy_tags = None
    dp.claims = ((-1, 2 * len(texts), bound),) + tuple(
        (lo, hi, bits) for lo, hi, bits, _tag in claims.past + claims.held)
    dp.forbid = fl.direct_forbid
    word = _lay_out_words(planned, int(first_word))
    for info, regs, sb in shared_fin:
        regs["shared"] = _shared_record(fl, sb, regs.pop("_shared_pairs"))
        sh = regs["shared"]
        if sh is not None:
            dp.shared += 1
            dp.shared_early += int(not sh["adjacent"])
            if sh["adjacent"]:
                info["notes"].append(
                    f"direct: its stores share scoreboard index {sb} with "
                    f"the kernel; their wait sits right in front of the "
                    f"kernel's own wait on it")
            else:
                cyc = [r.get("early_cycles") for r in sh["stores"]
                       if not r["adjacent"]]
                info["notes"].append(
                    f"direct: its stores share scoreboard index {sb} with "
                    f"the kernel, and their wait comes before the kernel's "
                    f"own wait on it: an early stall of at most "
                    + (f"{max(c for c in cyc if c is not None)} cycle(s)"
                       if any(c is not None for c in cyc)
                       else "the kernel event's remaining latency (no wait "
                            "on the index follows in its block)"))
    if log is not None and dp.log_points:
        # The log region after every direct word: the count word, then K u64 entries at an
        # 8-byte aligned word.
        log["count_word"] = word
        base = word + 1
        if (META_WORDS + base) % 2:
            base += 1
        log["base_word"] = base
        word = base + 2 * log["K"]
        dp.log = log
    elif log is not None:
        dp.log_why = "no loop point could take the firing log"
    dp.plan_ms = (time.perf_counter() - t0) * 1e3
    return planned, left, word - int(first_word), dp


# One STG.E.64 per log entry when an aligned pair is dead (False forces two STG.E).
LOG_WIDE = True


def _log_regs(free: List[int]):
    """(rd, rb, ri, wide) of one log site from dead R ``free``: wide when an aligned pair
    holds {clock, pid + 1} for one STG.E.64, else two STG.E. None when neither fits."""
    rd = (_pair_of(free) if LOG_WIDE and "narrow" not in ablate()
          else None)
    if rd is not None:
        rest = [r for r in free if r not in (rd, rd + 1)]
        rb = _pair_of(rest)
        rest = [r for r in rest if rb is None or r not in (rb, rb + 1)]
        if rb is not None and rest:
            return rd, rb, rest[0], True
    rb = _pair_of(free)
    if rb is None:
        return None
    rest = [r for r in free if r not in (rb, rb + 1)]
    if len(rest) < 2:
        return None
    return rest[0], rb, rest[1], False


def _snapshot(cache, claims, dp) -> tuple:
    """What rollback restores: the copy cache, the claims, the counts and D19's frame slots."""
    sp = getattr(dp, "spill", None)
    return (dict(cache), list(claims.held), dp.copies, dp.rebuilds,
            sp.book.snapshot() if sp is not None else None)


def rollback(cache, claims, dp, saved) -> None:
    cache.clear()
    cache.update(saved[0])
    claims.held = saved[1]
    dp.copies, dp.rebuilds = saved[2], saved[3]
    sp = getattr(dp, "spill", None)
    if len(saved) > 4 and saved[4] is not None and sp is not None:
        sp.book.restore(saved[4])


def _pick_sb(masks: Iterable[int], banned: set) -> Optional[int]:
    live = 0
    for m in masks:
        live |= m
    free = [i for i in range(6) if not live >> i & 1 and i not in banned]
    return free[-1] if free else None


def _run_ahead(fl, pair: int, row: int) -> int:
    """Rows past ``row`` the pair stays dead in its block."""
    blk = fl.cfg.block_of[row]
    s, e = fl.cfg.blocks[blk]
    m = _bit(fl, "R", pair) | _bit(fl, "R", pair + 1)
    n = 0
    for r in range(row + 1, e):  # blocks are [s, e)
        if fl.busy_at(r) & m:
            break
        n += 1
    return n


def cacheable(fl, s: _Site) -> bool:
    """May a copy made at ``s`` be reused later in its block? Not before a branch target:
    it runs on the fall-through only."""
    return not (s.pos == "before" and s.row in fl.branch_targets)


_AMBIGUOUS = ("copy", "ambiguous")

def _lay_out_words(planned: List[PlannedPoint], first: int) -> int:
    """Lay out the record's clock words: wide-store pairs at even words first, every other
    stamp one word each in planning order, filling alignment gaps (a pad word per misaligned
    pair grew the Llama-1B record past its 32 MiB budget). -> next word."""
    pairs = []
    rest = []
    for pp in planned:
        hs = [h for h in (pp.home_pre, pp.home) if h is not None]
        hs = list({id(h): h for h in hs}.values())
        info = hs[0].store if hs else None
        sites_ = (info or {}).get("regs", {}).get("sites") or []
        if (info and info["variant"] == VARIANT_HELD and len(hs) == 2
                and sites_ and sites_[-1].get("wide")):
            pairs.append(hs)
        else:
            rest.extend(hs)
        if pp.home_prod is not None and pp.home_prod.slots:
            # THE HELD PRODUCER STAMP: one word of its own (none for a firing-log entry)
            rest.append(pp.home_prod)
    w = first
    for lanes in pairs:
        while (META_WORDS + w) % 2:
            if rest:
                rest.pop(0).slots = (w,)
            w += 1
        for i, h in enumerate(lanes):
            h.slots = (w + i,)
        w += 2
    for h in rest:
        h.slots = (w,)
        w += 1
    return w


def _copy_tag(dp, s: _Site, tag) -> None:
    """Remember the copy-cache tag of the address pair a store site reads (the late wait's)."""
    tags = getattr(dp, "copy_tags", None)
    if tags is not None:
        key = (s.row, s.pos)
        # Two stores at one slot reading different copies: no tag.
        tags[key] = tag if tags.get(key, tag) == tag else _AMBIGUOUS


def _address(fl, s: _Site, busy: int, claims: _Claims, cache, dp: DirectPlan,
             n_extra: int, need_data: int, stamp_first: bool = False):
    """The record address at store site ``s`` and ``need_data`` stamp registers: (regs,
    data) or (None, why). ``stamp_first``: the stamp is read before the address rows, so a
    rebuild cannot reuse its index register for it. A UR copy is reused within its block
    while the pair stayed dead."""
    free = fl.free_units("R", busy)
    if dp.record == ADDR_R:
        if len(free) < need_data:
            return None, (dead_words(len(free), s.row, s.pos)
                          + f"; the stamp needs {need_data}")
        return {"pair": dp.unit, "copy": False}, free[:need_data]
    if dp.record == ADDR_UR:
        blk = fl.cfg.block_of[s.row]
        hit = cache.get(blk)
        if hit is not None:
            pair, copy_slot, _last = hit
            m = _bit(fl, "R", pair) | _bit(fl, "R", pair + 1)
            lo_row = copy_slot // 2
            span = fl.busy_span(lo_row + (copy_slot % 2), s.row) if \
                lo_row + (copy_slot % 2) <= s.row else 0
            tag = ("copy", blk, copy_slot)
            if (copy_slot < s.slot and not (span & m)
                    and not (site_busy(fl, s) & m)
                    and not (claims.busy(copy_slot + 1, s.slot, skip=tag) & m)):
                data = [r for r in free if r not in (pair, pair + 1)]
                if len(data) >= need_data:
                    cache[blk] = (pair, copy_slot, s.slot)
                    claims.add(copy_slot, s.slot, m, tag=tag)
                    _copy_tag(dp, s, tag)
                    return {"pair": pair, "copy": False}, data[:need_data]
        cands = [r for r in free if r % 2 == 0 and r + 1 in free]
        best = None
        for p in cands:
            data = [r for r in free if r not in (p, p + 1)]
            if len(data) < need_data:
                continue
            run = _run_ahead(fl, p, s.row)
            if best is None or run > best[0]:
                best = (run, p, data)
        if best is None:
            return None, (dead_words(len(free), s.row, s.pos)
                          + f"; the copy of the record address needs "
                          f"an even pair and the stamp {need_data} more")
        _run, p, data = best
        if cacheable(fl, s):
            cache[blk] = (p, s.slot, s.slot)
        claims.add(s.slot, s.slot, _bit(fl, "R", p) | _bit(fl, "R", p + 1),
                   tag=("copy", blk, s.slot))
        _copy_tag(dp, s, ("copy", blk, s.slot))
        return {"pair": p, "copy": True}, data[:need_data]
    # The rebuild: a pair, Rt, Rc and one per extra dimension.
    p = _pair_of(free)
    rest = [r for r in free if p is None or r not in (p, p + 1)]
    need = 2 + n_extra
    own = need_data if stamp_first else max(0, need_data - 1)
    if p is None or len(rest) < need + own:
        return None, (dead_words(len(free), s.row, s.pos)
                      + f"; rebuilding the record address needs an "
                      f"even pair and {need} more, the stamp "
                      f"{need_data}")
    regs = {"pair": p, "tid": rest[0], "cta": rest[1],
            "extra": rest[2:need]}
    # A pre or single stamp reuses the index register once the address is formed.
    data = (rest[need:need + need_data] if stamp_first
            else [rest[0]] + rest[need:need + need_data - 1])
    return regs, data


def tail_site(fl, s: _Site) -> _Site:
    """Where a stamp captured at ``s`` is stored: ``s``, or past a live reuse window the first
    free slot later in its block (the deferred store; the CS2R reads no GPR and stays). ``s``
    when the block has none: the emitter then clears the .reuse flags of the windows its rows
    would split (``Emitter._clear_reuse``)."""
    if not reuse_blocked(fl, s):
        return s
    from .liveness import _CF_ROOTS
    blk = fl.cfg.block_of[s.row]
    _start, end = fl.cfg.blocks[blk]
    for r in range(s.row + 1, end):
        if stops_walk(fl.program.insts[r - 1].root) and r - 1 > s.row:
            return s
        c = _Site(s.role, r, "before")
        if not reuse_blocked(fl, c):
            return c
    last = end - 1
    if last >= s.row and fl.program.insts[last].root not in _CF_ROOTS:
        c = _Site(s.role, last, "after")
        if c.slot > s.slot and not reuse_blocked(fl, c):
            return c
    return s


def _span_busy(fl, a: _Site, b: _Site) -> int:
    """Units busy anywhere from site ``a`` through site ``b`` (one block)."""
    bits = site_busy(fl, a) | site_busy(fl, b)
    if b.row > a.row:
        bits |= fl.busy_span(a.row, b.row)
    for r in range(a.row, b.row + 2):
        bits |= _forbid(fl, r)
    return bits


def _place_point(fl, q, st: List[_Site], before, after, banned_sb, bound,
                 claims: _Claims, cache, dp: DirectPlan, n_extra: int,
                 log: Optional[dict] = None):
    """-> ((variant, regs, sb), None) or (None, why). ``log``: a PHASE 2 loop point, each
    site storing its own log entry."""
    if not st:
        return None, "no capture site"
    tails = {id(s): tail_site(fl, s) for s in st}
    masks = [before[x.row] if x.pos == "before" else after[x.row]
             for s in st for x in (s, tails[id(s)])]
    sb = _pick_sb(masks, banned_sb)
    shared = False
    if sb is None:
            # The shared index: every index may hold a kernel event here.
        last = max((tails[id(s)] for s in st), key=lambda x: x.slot)
        sb = (_shared_sb(fl, last, banned_sb)
              if "noshare" not in ablate() else None)
        if sb is None:
            return None, ("every scoreboard index may hold a kernel event where "
                          "its stores go, and a DEPBAR counts every one")
        shared = True
    pre = [s for s in st if s.role == "pre"]
    post = [s for s in st if s.role == "post"]
    desc_need = dp.desc is None and fl.arch in DESC_ARCHES
    # The held attempt may cache a copy and make claims it then gives up: undone before split.
    snap = _snapshot(cache, claims, dp)
    if HELD_PAIRS and log is None and len(st) == 2 and pre and post:
        lo, hi = pre[0], post[0]
        t = tails[id(hi)]
        if (fl.cfg.block_of[lo.row] == fl.cfg.block_of[hi.row]
                and lo.row <= hi.row
                # Taken entries skip a pre before a branch target and would store a stale
                # register: split stores each stamp where it is taken.
                and not (lo.pos == "before" and lo.row in fl.branch_targets)):
            # Held: one register from the pre stamp through the stores.
            across = (_span_busy(fl, lo, t) | bound
                      | claims.busy(lo.slot, t.slot)
                      | _cached_bits(fl, cache, lo.row))
            free_x = fl.free_units("R", across)
            if free_x:
                rp = free_x[0]
                mp = _bit(fl, "R", rp)
                # The post stamp lives to its store; the address only at the store.
                b_post = (_span_busy(fl, hi, t) | bound | mp
                          | claims.busy(hi.slot, t.slot))
                # The wide store: an even pre register with a dead odd partner takes both
                # stamps in one STG.E.64 (GB202: two STG.E +58 cycles a site, one +26).
                wide = None
                # Not on the per-point rebuild: its address rows take registers by their own rules.
                if (WIDE_HELD and "nowide" not in ablate()
                        and dp.record != ADDR_REBUILD):
                    b_post0 = (_span_busy(fl, hi, t) | bound
                               | claims.busy(hi.slot, t.slot))
                    odd = set(fl.free_units("R", b_post0))
                    wide = next((r for r in free_x
                                 if r % 2 == 0 and r + 1 in odd), None)
                if wide is not None:
                    rp = wide
                    mp = _bit(fl, "R", rp)
                    m2 = mp | _bit(fl, "R", rp + 1)
                    b_w = (_span_busy(fl, hi, t) | bound | m2
                           | claims.busy(hi.slot, t.slot))
                    addr, data = _address(fl, t, b_w, claims, cache, dp,
                                          n_extra, need_data=0,
                                          stamp_first=True)
                    if addr is not None:
                        data = [rp + 1]
                    else:
                        wide = None
                        rp = free_x[0]
                        mp = _bit(fl, "R", rp)
                if wide is None:
                    addr, data = _address(fl, t, b_post, claims, cache, dp,
                                          n_extra, need_data=1,
                                          stamp_first=True)
                if addr is not None:
                    d_hi = _desc_pair(fl, b_post, addr, data) if desc_need else None
                    if not desc_need or d_hi is not None:
                        claims.add(lo.slot, t.slot, mp)
                        claims.add(hi.slot, t.slot, _bit(fl, "R", data[0]))
                        claims.add(t.slot, t.slot, _regs_bits(fl, addr, [], d_hi))
                        _count(dp, addr)
                        site = dict(addr, stamp=data[0], desc=d_hi)
                        if wide is not None:
                            site["wide"] = True
                            dp.wide += 1
                        if t is not hi:
                            site["tail"] = (t.row, t.pos)
                        regs = {"sites": [{"stamp": rp}, site],
                                "data": {"pre": rp, "post": data[0]}}
                        _late(fl, t, site, mp | _bit(fl, "R", data[0]), sb,
                              claims, dp)
                        if shared:
                            regs["shared"] = _shared_record(fl, sb, [(t, site)])
                            regs["_shared_pairs"] = [(t, site)]
                        return (VARIANT_HELD, regs, sb), None
    rollback(cache, claims, dp, snap)
    # Split (or a single): every site on its own.
    per_site, data_of = [], {}
    for s in st:
        t = tails[id(s)]
        deferred = t is not s
        busy = (_span_busy(fl, s, t) | bound | claims.busy(s.slot, t.slot)
                | (_cached_bits(fl, cache, s.row) if dp.record == ADDR_REBUILD
                   else 0))
        addr, data = _address(fl, t, busy, claims, cache, dp, n_extra,
                              need_data=1,
                              stamp_first=deferred or s.role == "post")
        victims = None
        if addr is None and log is None and dp.spill is not None:
            # D19: too few dead registers here, so spill live ones (knob off: name what
            # spill: true would spill).
            got, victims = _spill_site(fl, q, s, t, busy, bound, claims,
                                       cache, dp, n_extra, sb, deferred,
                                       shared=shared)
            if got is None:
                return None, f"{data}; {victims}"
            addr, data = got
            busy = busy & ~_victim_bits(fl, victims)
        if addr is None:
            return None, data
        d = _desc_pair(fl, busy, addr, data) if desc_need else None
        if desc_need and d is None:
            return None, (f"no even UR pair is dead at {row_ref(s.row)} ({s.pos}) "
                          f"for the memory descriptor")
        if log is not None:
            # The entry: data pair (clock, pid + 1), the entry's address pair, the index.
            taken = (_regs_bits(fl, addr, [], d) | _bit(fl, "R", addr["pair"])
                     | _bit(fl, "R", addr["pair"] + 1))
            free = [r for r in fl.free_units("R", busy | taken)]
            got = _log_regs(free)
            if got is None:
                return None, (dead_words(len(free), t.row, t.pos)
                              + " beside the address; a log entry "
                              "needs an even pair and two more")
            rd, rb, ri, wide = got
            dbits = _bit(fl, "R", rd) | (_bit(fl, "R", rd + 1) if wide else 0)
            claims.add(s.slot, t.slot, dbits)
            claims.add(t.slot, t.slot, taken | _bit(fl, "R", rb)
                       | _bit(fl, "R", rb + 1) | _bit(fl, "R", ri))
            _count(dp, addr)
            # The tag's role bit marks the post of a pair only: a post-only wait is a single
            # and decodes as an arrival.
            site = dict(addr, stamp=rd, desc=d,
                        log={"ri": ri, "rb": rb, "pid": int(q.pid),
                             "wide": wide, "post": s.role == "post" and bool(pre)})
            if deferred:
                site["tail"] = (t.row, t.pos)
            per_site.append(site)
            data_of.setdefault(s.role, rd)
            continue
        claims.add(s.slot, t.slot, _bit(fl, "R", data[0]))
        claims.add(t.slot, t.slot, _regs_bits(fl, addr, [], d))
        _count(dp, addr)
        site = dict(addr, stamp=data[0], desc=d)
        if deferred:
            site["tail"] = (t.row, t.pos)
        if victims:
            site["spill"] = [v.record() for v in victims]
            for v in victims:
                lo = v.stl if v.stl is not None else s.slot
                hi = v.wait if v.wait is not None else t.slot
                claims.add(lo, hi, _bit(fl, "R", v.reg))
        per_site.append(site)
        data_of.setdefault(s.role, data[0])
    # The late wait, once every site of the point holds its registers (a spilled site keeps
    # its wait right behind its store: the LDL follows).
    for s, site in zip(st, per_site):
        if site.get("spill"):
            continue
        bits = _bit(fl, "R", site["stamp"])
        if site.get("log"):
            lg = site["log"]
            bits |= (_bit(fl, "R", _pid_reg(site)) | _bit(fl, "R", lg["rb"])
                     | _bit(fl, "R", lg["rb"] + 1))
        _late(fl, tails[id(s)], site, bits, sb, claims, dp)
    variant = VARIANT_SINGLE if len(st) == 1 else VARIANT_SPLIT
    regs = {"sites": per_site, "data": data_of}
    if log is not None:
        regs["log"] = True
    if shared:
        pairs = [(tails[id(s)], site) for s, site in zip(st, per_site)]
        regs["shared"] = _shared_record(fl, sb, pairs)
        regs["_shared_pairs"] = pairs
    return (variant, regs, sb), None


def _victim_bits(fl, victims) -> int:
    bits = 0
    for v in victims or ():
        bits |= _bit(fl, "R", v.reg)
    return bits


def _spill_site(fl, q, s: _Site, t: _Site, busy: int, bound: int, claims,
                cache, dp: DirectPlan, n_extra: int, sb: int, deferred: bool,
                shared: bool = False):
    """D19 at a split site whose _address found too few dead registers: spill.choose retries
    the allocation with live victims made free. -> ((addr, data), [Victim]) or (None, why);
    with the knob off always None, the why saying what ``spill: true`` would try
    (spill.hint). A copy of the record address into a victim pair is never cached: its LDL
    restores the pair right behind the store."""
    from ..regsite import spill as spill_mod
    sp = dp.spill
    stamp_first = deferred or s.role == "post"
    hard = bound | claims.busy(s.slot, t.slot)
    if dp.record == ADDR_REBUILD:
        hard |= _cached_bits(fl, cache, s.row)
    if shared:
        # The shared index may hold a kernel event: the spill's waits would stall on it inside
        # the measured interval (hang mode spills there: it measures where warps stop).
        why = ("this site's scoreboard index is shared with the kernel (THE "
               "SHARED INDEX), and the spill's waits would stall on the "
               "kernel's events inside the measured interval")
        return None, (f"spill: {why}" if sp.on
                      else f"spill: true would not time it either ({why})")
    if not sp.on:
        # The knob-off clause: the cheap filters only, no state touched.
        return None, spill_mod.hint(fl, sp.ko, lo=s.slot, hi=t.slot,
                                    busy=busy, extra_hard=hard)
    blk = fl.cfg.block_of[t.row]
    prev = cache.get(blk)

    def alloc(bits):
        a, d = _address(fl, t, busy & ~bits, claims, cache, dp, n_extra,
                        need_data=1, stamp_first=stamp_first)
        return None if a is None else (a, d)

    def used(got):
        a, d = got
        return _regs_bits(fl, a, d, None) | _bit(fl, "R", a["pair"]) \
            | _bit(fl, "R", a["pair"] + 1)
    got, vic = spill_mod.choose(
        fl, sp.ko, sp.book, lo=s.slot, hi=t.slot,
        busy=busy, extra_hard=hard, alloc=alloc, used=used, sb=sb,
        claims_busy=lambda a, b: claims.busy(a, b))
    if got is None:
        return None, f"spill: {vic}"
    a, _d = got
    vbits = _victim_bits(fl, vic)
    if a.get("copy") and (_bit(fl, "R", a["pair"]) | _bit(fl, "R", a["pair"] + 1)) & vbits:
        # The LDL overwrites the pair right behind the store: no later point may reuse it.
        if prev is None:
            cache.pop(blk, None)
        else:
            cache[blk] = prev
    return got, vic


# The late wait on or off: an A/B hook, and the driver's graceful retry builds again with
# it off after a wait-restore hazard.
LATE_WAIT = True
_LATE_WAIT_OFF = False


def set_late_wait(on: bool) -> None:
    global _LATE_WAIT_OFF
    _LATE_WAIT_OFF = not on


def late_on() -> bool:
    return (LATE_WAIT and not _LATE_WAIT_OFF
            and "nolate" not in ablate())


def _next_waiter(fl, sb: int, g0: int) -> Optional[int]:
    """The first kernel row at or after ``g0`` in its block that waits on ``sb``."""
    ctrl = getattr(fl, "direct_ctrl", None) or ()
    if not 0 <= g0 < fl.n:
        return None
    _s, end = fl.cfg.blocks[fl.cfg.block_of[g0]]
    for g in range(g0, end):
        if ctrl[g][4] >> sb & 1:
            return g
    return None


def _shared_sb(fl, t: _Site, banned: set) -> Optional[int]:
    """The shared index: our store adds an event to a kernel index's counter and our wait
    drains it with the kernel's, correct whatever the kernel does, slower only while its
    event is pending (DEPBAR-counted indices are banned). Pick the index whose next kernel
    wait comes soonest, so ours lands right in front of it."""
    g0 = t.row + (1 if t.pos == "after" else 0)
    best = None
    for i in range(6):
        if i in banned:
            continue
        w = _next_waiter(fl, i, g0)
        key = (w is None, (w - g0) if w is not None else 0, i)
        if best is None or key < best[0]:
            best = (key, i)
    return best[1] if best else None


def _shared_record(fl, sb: int, stores) -> dict:
    """What sharing ``sb`` costs per store: adjacent to the kernel's own wait, or earlier by
    at most the issue cycles of the kernel rows between."""
    ctrl = getattr(fl, "direct_ctrl", None) or ()
    out = []
    for t, site in stores:
        w = site.get("wait")
        if w is None:
            row = t.row + (1 if t.pos == "after" else 0)
        else:
            row = w[0] + (1 if w[1] == "after" else 0)
        waiter = _next_waiter(fl, sb, row) if row < fl.n else None
        rec = {"index": sb, "waiter_row": waiter,
               "adjacent": waiter is not None and waiter == row}
        if waiter is not None and waiter != row:
            rec["early_cycles"] = sum(int(ctrl[g][0]) for g in range(row, waiter))
        out.append(rec)
    return {"index": sb, "stores": out,
            "adjacent": all(r["adjacent"] for r in out)}


def row_leaves_store(fl, row: int, bits: int, sb: int, c) -> bool:
    """May kernel row ``row`` run while our store still reads ``bits`` on ``sb``? It must not
    write or read those registers (regflow's sets, every width) nor name the index."""
    return not (fl.writes_at(row) & bits or fl.reads_at(row) & bits
                or sb in (c[2], c[3]) or c[4] >> sb & 1)


def late_wait(fl, t: _Site, bits: int, sb: int, claims: "_Claims",
              skip=None, skip_bits: int = 0):
    """The late wait: place the store's closing wait as late as safe, past every following
    row of the block that leaves the store alone and past no other point's claim, so the
    store's read overlaps them. It stops at a BRX's index tail (``fl.direct_tails``): a NOP
    inside one costs the BRX its proven landings. -> (row, pos) for the NOP, or None:
    right behind the store."""
    ctrl = getattr(fl, "direct_ctrl", None)
    if not late_on() or ctrl is None:
        return None
    tails = getattr(fl, "direct_tails", None) or {}
    if t.row == 0 and t.pos == "before":
        # The entry timer's read goes right behind the entry stamp through a scratch R the
        # store's registers do not exclude, so the store closes first.
        return None
    from .liveness import _CF_ROOTS
    blk = fl.cfg.block_of[t.row]
    _start, end = fl.cfg.blocks[blk]
    g0 = t.row + (1 if t.pos == "after" else 0)  # first row after the store
    g = g0
    while g < end:
        if (fl.program.insts[g].root in _CF_ROOTS
                or stops_walk(fl.program.insts[g].root)
                or (g > g0 and g in fl.branch_targets)):
            # A collective's back edge or a branch landing here would skip our wait.
            break
        if g in tails and g + 1 in tails:
            break                                   # past row g is inside an index tail
        if not row_leaves_store(fl, g, bits, sb, ctrl[g]):
            break
        if _forbid(fl, g + 1) & bits:
            break
        held = claims.busy(t.slot + 1, 2 * (g + 1))
        if skip is not None and skip_bits:
            # Another reader of the same cached copy only reads the pair.
            held = (held & ~skip_bits) | (
                claims.busy(t.slot + 1, 2 * (g + 1), skip=skip) & skip_bits)
        if held & bits:
            break
        g += 1
    if g == g0:
        return None
    if g < end:
        return (g, "before")
    return (end - 1, "after")


def _late(fl, t: _Site, site: dict, data_bits: int, sb: int, claims, dp) -> None:
    """Move a store's closing wait late and claim what it still reads until then. In
    plan_points the move is queued and planned once every point of the block holds its
    registers, so it never takes a register a later point needed (sliding each wait as its
    point was planned lost the Llama-1B build 61 points)."""
    q = getattr(dp, "late_q", None)
    if q is not None:
        q.append((t, site, data_bits, sb))
        return
    _late_now(fl, t, site, data_bits, sb, claims, dp)


def _flush_late(fl, dp, claims, before_slot: Optional[int] = None) -> None:
    """Plan the queued late waits whose store sits before ``before_slot`` (None: all)."""
    q = getattr(dp, "late_q", None)
    if not q:
        return
    keep = []
    for item in q:
        t = item[0]
        if before_slot is not None and t.slot >= before_slot:
            keep.append(item)
            continue
        _late_now(fl, *item, claims, dp)
    q[:] = keep


def _late_now(fl, t: _Site, site: dict, data_bits: int, sb: int, claims,
              dp) -> None:
    bits = data_bits
    if dp.record != ADDR_R or "tid" in site:
        # A copied or rebuilt pair is the point's; no row writes the whole-function R pair.
        bits |= _bit(fl, "R", site["pair"]) | _bit(fl, "R", site["pair"] + 1)
    if site.get("desc") is not None:
        bits |= _bit(fl, "UR", site["desc"]) | _bit(fl, "UR", site["desc"] + 1)
    # A cached copy's pair is only read by later reuses, so its claim carries the copy's tag.
    tag = (getattr(dp, "copy_tags", None) or {}).get((t.row, t.pos))
    if tag == _AMBIGUOUS:
        tag = None
    pair = 0
    if tag is not None and (dp.record != ADDR_R or "tid" in site):
        pair = _bit(fl, "R", site["pair"]) | _bit(fl, "R", site["pair"] + 1)
    w = late_wait(fl, t, bits, sb, claims, skip=tag, skip_bits=pair)
    if w is None:
        return
    site["wait"] = w
    slot = 2 * w[0] + (1 if w[1] == "after" else 0)
    claims.add(t.slot, slot, bits & ~pair)
    claims.add(t.slot, slot, pair, tag=tag)


def _cached_bits(fl, cache, row: int) -> int:
    hit = cache.get(fl.cfg.block_of[row])
    if hit is None:
        return 0
    return _bit(fl, "R", hit[0]) | _bit(fl, "R", hit[0] + 1)


def _count(dp: DirectPlan, addr: dict) -> None:
    if addr.get("copy"):
        dp.copies += 1
    if "tid" in addr:
        dp.rebuilds += 1


def _regs_bits(fl, addr: dict, data, desc) -> int:
    bits = 0
    for r in data:
        bits |= _bit(fl, "R", r)
    if addr.get("copy") or "tid" in addr:
        bits |= _bit(fl, "R", addr["pair"]) | _bit(fl, "R", addr["pair"] + 1)
    for k in ("tid", "cta"):
        if addr.get(k) is not None:
            bits |= _bit(fl, "R", addr[k])
    for r in addr.get("extra") or ():
        bits |= _bit(fl, "R", r)
    if desc is not None:
        bits |= _bit(fl, "UR", desc) | _bit(fl, "UR", desc + 1)
    return bits


def _desc_pair(fl, busy: int, addr, data) -> Optional[int]:
    """A UR pair dead at the site for the descriptor, never one a scoreboarded kernel row
    loads: an in-flight uniform load holds no source, so its late write could land on ours."""
    free = fl.free_units("UR", busy | ur_loaded(fl))
    return _pair_of(free)


def ur_loaded(fl) -> int:
    got = getattr(fl, "direct_ur_loaded", None)
    if got is not None:
        return got
    ctrl = getattr(fl, "direct_ctrl", None) or ()
    base, size = fl._prog_mod.CLASS_BASE["UR"], fl._prog_mod.CLASS_SIZE["UR"]
    mask = ((1 << size) - 1) << base
    bits = 0
    for r, c in enumerate(ctrl):
        if 0 <= c[2] < 6:
            bits |= fl.writes_at(r) & mask
    fl.direct_ur_loaded = bits
    return bits


# D4.6 in direct capture: THE HELD PRODUCER STAMP.
#
# A wait's total latency is post - producer stamp - const (emit.total_const). Direct capture
# reads the producer stamp right after the producer row into a register free from there to the
# wait's post store, and stores it there with the post stamp. Between the producer and the wait
# sit that one CS2R and, for a pair that is not held (a split pair, or any pair in the firing
# log), the pre site's own rows that land before the waiter: its head rows before the pre CS2R
# count in the total and its hidden part, and its store rows after it in the total and the
# exposed wait, as other points' rows do in detailed capture. A pre run deferred past the waiter
# (tail_site) counts in neither. assign_producer_stamps(block_only=True) keeps only an
# unguarded producer in the wait's own basic block; this pass then checks the rest of the
# allow-list on the planned layout, and a stamp that fails any of it is dropped with its reason
# (the point keeps its exposed wait). It runs per block once every point of the block holds its
# registers and its late waits are placed (plan_points), adds claims only, and moves nothing.

# The loops modes whose default latency (LATENCY_DEFAULT) direct capture honours: none. A
# default must not cost a caller what main keeps: producer words can break
# the read-back budget, drop the entry timer or narrow the captured warps, and in the firing log
# a stamped point takes three log entries per firing instead of two. So direct capture keeps the
# exposed wait by default, and a request that names latency 'total' or 'total-global' takes the
# producer stamps.
DEFAULT_TOTAL_LOOPS = ()

DEFAULT_KEPT_LAST = ("capture_mode 'direct' measures the exposed wait unless the request names "
                     "latency 'total' or 'total-global'; the default 'total-global' is not "
                     "applied here.")
DEFAULT_KEPT_LOG = ("capture_mode 'direct' with loops 'immediate' keeps the exposed wait unless "
                    "the request names latency 'total' or 'total-global': a producer stamp adds "
                    "one log entry to each firing of its point, so a log of K entries holds fewer "
                    "firings (a log that holds one stamped point keeps about K/3 firings instead "
                    "of K/2).")

PRODUCER_KINDS = ("sb_wait", "bar")  # points._PRODUCER_STAMP_KINDS


def direct_latency(latency: str, asked: Optional[str], *, log: bool
                   ) -> Tuple[str, Optional[str]]:
    """The latency a direct capture measures for a request (``asked``: the request's own value,
    None when it left latency to the default), and the sentence that says how to ask for a total
    when the default is kept at the exposed wait (else None)."""
    if latency == LATENCY_EXPOSED or asked is not None:
        return latency, None
    if log:
        return LATENCY_EXPOSED, DEFAULT_KEPT_LOG
    if "last" not in DEFAULT_TOTAL_LOOPS:
        return LATENCY_EXPOSED, DEFAULT_KEPT_LAST
    return latency, None


def _slot(row: int, pos: str) -> int:
    return 2 * int(row) + (1 if pos == "after" else 0)


def _post_store(info: dict):
    """(store site dict, its stamp's _Site) of a point's post stamp, or (None, None)."""
    for k, (role, row, pos) in enumerate(info["sites"]):
        if role != "post":
            continue
        a = info["regs"]["sites"][1 if info["variant"] == VARIANT_HELD else k]
        return a, _Site(role, row, pos)
    return None, None


def _store_end(a: dict, post: _Site) -> Tuple[int, int, str]:
    """(slot, row, pos) of the closing wait of the store at site ``a``: the late wait, else
    right behind the stores at the deferred tail or at the stamp."""
    if a.get("wait") is not None:
        row, pos = a["wait"]
    elif a.get("tail") is not None:
        row, pos = a["tail"]
    else:
        row, pos = post.row, post.pos
    return _slot(row, pos), row, pos


def _wait_slots(info: dict) -> List[Tuple[int, int]]:
    """(slot, row) of every row run a direct point inserts that waits on its index
    (direct_rows.specs_for): the stamp's own run when D19's STLs lead it (their wait stays
    there when the stores are deferred); the run holding the site's stores (its deferred
    tail, else the stamp's run) when the store's closing wait stays there or the run waits
    for a rebuilt address, a descriptor or D19's LDLs; the late closing wait; and the late
    wait of D19's LDLs. A run that only arms the index (a store whose wait went late, an
    early STL) is not one."""
    out = []
    held = info["variant"] == VARIANT_HELD
    for k, (role, row, pos) in enumerate(info["sites"]):
        if held and role == "pre":
            continue  # a held pair's pre site is its clock read alone
        a = info["regs"]["sites"][1 if held else k]
        spill = a.get("spill") or ()
        if spill:
            out.append((_slot(row, pos), row))
        run = a.get("tail") or (row, pos)
        if (a.get("wait") is None or "tid" in a or a.get("desc") is not None
                or any(v.get("wait") is None for v in spill)):
            out.append((_slot(*run), run[0]))
        if a.get("wait") is not None:
            out.append((_slot(*a["wait"]), a["wait"][0]))
        for v in spill:
            if v.get("wait") is not None:
                out.append((_slot(*v["wait"]), v["wait"][0]))
    return out


def _window(info: dict) -> Optional[Tuple[int, int, int, int]]:
    """(first slot, last slot, pre row, post row) of a pair's measured interval, else None."""
    pres = [(_slot(r, p), r) for role, r, p in info["sites"] if role == "pre"]
    posts = [(_slot(r, p), r) for role, r, p in info["sites"] if role == "post"]
    if not pres or not posts:
        return None
    lo, hi = min(pres), max(posts)
    return lo[0], hi[0], lo[1], hi[1]


def _producer_indices(q) -> set:
    """Every scoreboard index the wait at ``q`` waits on that its producer row arms (a row may
    arm a read index and a write index)."""
    return {int(pr.barrier) for pr in q.producers
            if pr.row == q.producer_row and pr.barrier in q.wait_bits and pr.barrier >= 0}


def _busy_over(fl, a: _Site, b: _Site) -> int:
    """Kernel units a register of ours may not use from site ``a`` to site ``b`` (one block):
    every unit live or forbidden there, and every unit a row from ``a``'s on reads or writes
    (a load's results land late, through its scoreboard)."""
    bits = _span_busy(fl, a, b)
    for r in range(a.row, b.row + 1):
        bits |= fl.writes_at(r) | fl.reads_at(r)
    return bits


def _held_busy(fl, p_row: int, end_row: int, end_pos: str) -> int:
    """Kernel units a held producer stamp may not use from the slot behind the producer row to
    the closing wait at (``end_row``, ``end_pos``)."""
    return _busy_over(fl, _Site("prod", p_row, "after"), _Site("prod", end_row, end_pos))


# T13: the firing log's producer entry has no registers.
NO_ENTRY_REGS = ("no registers are free for the held clock and the producer's log entry together: "
                 "the entry needs an even pair and one more at the post's store, beside the held "
                 "register")


def _plan_log_entry(fl, a: dict, post: _Site, end: Tuple[int, int, str], held: List[int],
                    claims: _Claims, cache, bound: int) -> Optional[Tuple[int, dict]]:
    """The held register and the registers of the producer's own firing-log entry, which the
    post site writes right before the post's entry (direct_rows.prod_log_rows): an even pair
    for the entry's address and one more for the index and then the tag, free from that site's
    run to the closing wait of its stores. ``held``: the registers free over the whole hold.
    The held register is the first of them that leaves such a pair and one more, so it never
    takes the only pair. -> (held register, {"rb", "ri"}) with the entry's claim added, or None
    when no choice fits (nothing changed)."""
    run_row, run_pos = a.get("tail") or (post.row, post.pos)
    run_slot = _slot(run_row, run_pos)
    end_slot, end_row, end_pos = end
    busy = (_busy_over(fl, _Site("prod", run_row, run_pos), _Site("prod", end_row, end_pos))
            | bound | claims.busy(run_slot, end_slot) | _cached_bits(fl, cache, run_row))
    free = fl.free_units("R", busy)
    for reg in held:
        left = [r for r in free if r != reg]
        rb = _pair_of(left)
        rest = [r for r in left if rb is None or r not in (rb, rb + 1)]
        if rb is not None and rest:
            claims.add(run_slot, end_slot,
                       _bit(fl, "R", rb) | _bit(fl, "R", rb + 1) | _bit(fl, "R", rest[0]))
            return reg, {"rb": rb, "ri": rest[0]}
    return None


def _plan_producer(fl, pp: PlannedPoint, planned: List[PlannedPoint], claims: _Claims,
                   cache, bound: int) -> Optional[str]:
    """Hold ``pp``'s producer stamp to its post store: set ``pp.home_prod`` and the store site's
    ``prod`` and claim the register -> None, or why not (nothing changed). In the firing log
    the post site writes the stamp as a log entry of its own instead of a record word."""
    q = pp.point
    p_row = q.producer_row
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    info = home0.store
    a, post = _post_store(info)
    if a is None:
        return "the wait is timed by its pre stamp only, so no total can end at it"
    lo = _slot(p_row, "after")
    # Another point's measured interval holding the producer: our CS2R would be inside it.
    for other in planned:
        if other is pp:
            continue
        h0 = other.home_pre if other.home_pre is not None else other.home
        win = _window(h0.store) if h0 is not None and h0.store else None
        if win is not None and win[0] <= lo <= win[1]:
            return (f"its producer at {row_ref(p_row)} lies inside the measured window of "
                    f"point {other.point.pid} ({row_ref(win[2])} to {row_ref(win[3])}), where a "
                    f"ktime stamp would add a row")
    # A wait of ours on the producer's own index between the producer and the wait ends the
    # load's latency early (a shared index, D17).
    idxs = _producer_indices(q)
    x_slot = _slot(q.row, "before")
    for other in planned:
        h0 = other.home_pre if other.home_pre is not None else other.home
        oinfo = h0.store if h0 is not None else None
        if not oinfo or int(oinfo["sb"]) not in idxs:
            continue
        idx = int(oinfo["sb"])
        hits = sorted(r for s, r in _wait_slots(oinfo) if lo <= s <= x_slot)
        if hits:
            return (f"a wait that ktime inserted at {row_ref(hits[0])} names index {idx}, the "
                    f"producer's own, before the wait at {row_ref(q.row)}, so it would end the "
                    f"producer's latency early")
    end = _store_end(a, post)
    end_slot, end_row, end_pos = end
    busy = (_held_busy(fl, p_row, end_row, end_pos) | bound | claims.busy(lo, end_slot)
            | _cached_bits(fl, cache, p_row))
    free = fl.free_units("R", busy)
    if not free:
        return (f"no register is free from the producer at {row_ref(p_row)} to the closing "
                f"wait of the post's store, so the stamp could not be held")
    reg, entry = free[0], None
    if info["regs"].get("log"):
        got = _plan_log_entry(fl, a, post, end, free, claims, cache, bound)
        if got is None:
            return NO_ENTRY_REGS
        reg, entry = got
    claims.add(lo, end_slot, _bit(fl, "R", reg))
    a["prod"] = {"reg": reg, "row": int(p_row), **({"log": entry} if entry else {})}
    # A log entry owns no record word (_lay_out_words gives none to an empty slots).
    pp.home_prod = Home(storage=STORAGE_STORE, regs=(f"R{reg}",),
                        slots=() if entry else (0,))
    pp.home_prod.store = info
    return None


def _producers_before(fl, planned: List[PlannedPoint], start: int, floor: Optional[int],
                      claims: _Claims, cache, bound: int) -> int:
    """Plan the held producer stamps of ``planned[start:]`` whose first site's block starts
    before slot ``floor`` (None: all): every point of those blocks is planned and their late
    waits placed. -> the index of the first point left for later (planning order is by the
    first site's row)."""
    k = start
    while k < len(planned):
        q = planned[k].point
        row = q.span[0] if q.span else q.row
        if floor is not None and 2 * fl.cfg.blocks[fl.cfg.block_of[row]][0] >= floor:
            break
        k += 1
    _plan_producers(fl, planned[start:k], planned, claims, cache, bound)
    return k


def _branch_target_notes(lost: List[PlannedPoint]) -> None:
    """The note of each wait point whose lone stamp sits behind a row a branch lands on,
    written once every held producer stamp is planned: a point holding one does not say that
    only the end of its wait is timed (model.branch_target_note)."""
    for pp in lost:
        pp.home.store["notes"].append(branch_target_note(pp.wait_lost, pp.point.nop_fix,
                                                         producer=pp.home_prod is not None))


def _plan_producers(fl, todo: List[PlannedPoint], planned: List[PlannedPoint],
                    claims: _Claims, cache, bound: int) -> None:
    """THE HELD PRODUCER STAMP for every point of ``todo`` whose wait names a producer row,
    in row order. A stamp that does not fit keeps its reason on the plan's point
    (``prod_why``, and a note the emitter records): the shared Point is not changed, since
    the planner may plan the same points again."""
    for pp in todo:
        q = pp.point
        if q.kind not in PRODUCER_KINDS or q.producer_row is None:
            continue
        why = _plan_producer(fl, pp, planned, claims, cache, bound)
        if why is None:
            continue
        pp.prod_why = why
        home0 = pp.home_pre if pp.home_pre is not None else pp.home
        home0.store["notes"].append(f"no producer stamp: {why}")


def producer_warnings(planned: Iterable[PlannedPoint]) -> List[str]:
    """One plan warning per wait whose producer stamp this plan could not hold."""
    return [f"no producer stamp for pid {pp.point.pid} ({pp.point.kind} "
            f"{row_ref(pp.point.row)}): {pp.prod_why}"
            for pp in sorted(planned, key=lambda x: x.point.pid) if pp.prod_why]


# T10': a wait the plan does not time at all, with the plan's own reason;
# the fallback where none was kept.
NOT_TIMED_WHY = "the wait itself is not timed (the plan kept no reason)"


def not_timed_why(reason: Optional[str]) -> str:
    """T10' for a wait the plan left out, from the reason its omission or the shard's
    direct.not_timed record gives (its "direct: " prefix dropped)."""
    r = str(reason or "").strip()
    if r.startswith("direct:"):
        r = r[len("direct:"):].strip()
    return f"the wait itself is not timed: {r}" if r else NOT_TIMED_WHY


# T15: the note when no wait point took a producer stamp. The field is
# present then only because some asked wait is listed, so the note always points at them.
NO_TOTAL = ("capture_mode 'direct' measures no total latency here, because no wait point took "
            "a producer stamp; each listed point's note says why.")


def latency_field(points, planned: Iterable[PlannedPoint], *, requested: str,
                  kept: Optional[str], untimed: Optional[Dict[int, str]] = None,
                  dropped: Iterable[dict] = ()) -> Optional[dict]:
    """The plan's ``selection.latency`` for a direct capture: {requested, effective, note,
    points}, the one shape the other modes use too, or None when the request asks no total
    (``requested`` 'exposed') or every wait it asks one of has its total measured. ``kept``:
    the sentence that says why the default stays at the exposed wait (direct_latency's).

    ``points``: the request's points as discovery found them (the planner's pristine copies),
    so a point the plan could not home is still listed, with its reason from ``untimed``
    ({pid: why}, the budget's left_out and the shard's direct.not_timed; T10'). ``dropped``:
    the waits an earlier round's degrade dropped whole whose producer the mode asks
    (PointPlan.dropped_asked, {row, pc, why}); they have no pid, so they are listed after the
    others, by row, with T10' and the degrade's reason. The note's M counts the waits it speaks
    of: the stamped ones and the timed pairs without a stamp, which keep the exposed wait. A
    pre-only, post-only or untimed wait without a stamp is listed with its reason but keeps no
    exposed wait, so it is not among the M. With no stamped wait the note is T15."""
    if requested == LATENCY_EXPOSED:
        return None
    if kept is not None:
        return {"requested": requested, "effective": LATENCY_EXPOSED, "note": kept,
                "points": []}
    untimed = untimed or {}
    by_pid = {pp.point.pid: pp for pp in planned}
    asked = sorted((p for p in points if getattr(p, "producer_asked", False)
                    and p.kind in PRODUCER_KINDS), key=lambda p: p.pid)
    stamped = {p.pid for p in asked if p.pid in by_pid and by_pid[p.pid].home_prod is not None}
    exposed = {p.pid for p in asked if p.pid in by_pid and p.pid not in stamped
               and by_pid[p.pid].home_pre is not None and by_pid[p.pid].home is not None}
    missing = []
    for p in asked:
        if p.pid in stamped:
            continue
        if p.pid in by_pid:
            # The plan's reason, else the trial copy's (the fitter's drop sets it there), else
            # discovery's.
            pp = by_pid[p.pid]
            why = (pp.prod_why or getattr(pp.point, "producer_why", None)
                   or getattr(p, "producer_why", None))
        else:
            why = not_timed_why(untimed.get(p.pid))
        missing.append({"pid": int(p.pid), "row": int(p.row), "pc": str(p.pc),
                        "why": why or "its producer stamp was not planned (no reason was kept)"})
    for d in sorted(dropped, key=lambda d: d["row"]):
        missing.append({"pid": None, "row": int(d["row"]), "pc": str(d["pc"]),
                        "why": not_timed_why(d.get("why"))})
    if not missing:
        return None
    if stamped:
        note = (f"capture_mode 'direct' measures total latency for {len(stamped)} of "
                f"{len(stamped) + len(exposed)} wait point(s) with a producer stamp; the rest "
                f"keep the exposed wait, and each one's note says why.")
    else:
        note = NO_TOTAL
    return {"requested": requested,
            "effective": requested if stamped else LATENCY_EXPOSED,
            "note": note, "points": missing}


def words_per_warp_estimate(selection=None, *, points=None, loops: str,
                            log_overflow: Optional[str] = None, facts=None,
                            timebase: str = "on") -> Tuple[int, str]:
    """The fixed record words a direct plan of these points would need, before any plan.
    -> (words, "estimate").

    Meta words, one word per stamp (exits excepted) and per producer stamp a wait names (D4.6:
    an upper bound, since the plan holds a stamp only where the allow-list lets it), one per
    EXIT row, the entry timer's word, the block's stamps and timer words, the rank words of
    warp groups, aligned. With points and facts the stamps come from each point's sites
    (exact); points alone count two per wait or span; facts and a selection discover the
    points, with no producer stamps. Never below the plan's words.
    """
    from .model import LOOP_IMMEDIATE, LOOP_MODES
    from .hang import PAIR_KINDS
    if loops not in LOOP_MODES:
        raise KtimeError("ktime_selection",
                         f"loops {loops!r}: one of {list(LOOP_MODES)}")
    if log_overflow is not None and log_overflow not in LOG_OVERFLOWS:
        raise KtimeError("ktime_selection",
                         f"log_overflow {log_overflow!r}: one of "
                         f"{list(LOG_OVERFLOWS)}")
    if points is None:
        if facts is None:
            raise KtimeError(
                "ktime_selection",
                "words_per_warp_estimate needs points= (plan.discover_points"
                "(facts, selection=...).points) or facts= with the selection")
        from . import plan as plan_mod
        from .model import LATENCY_EXPOSED
        points = plan_mod.discover_points(facts, selection=selection,
                                          latency=LATENCY_EXPOSED).points
    points = list(getattr(points, "points", points))
    texts = getattr(facts, "texts", None) if facts is not None else None
    targets = facts.branch_target_rows() if texts is not None else None
    stamps, exits, entry = 0, 0, False
    for q in points:
        if q.kind == "exit":
            exits += 1
            continue
        entry = entry or q.kind == "entry"
        if texts is not None:
            st, _notes = sites(q, texts, targets)
            stamps += len({s.role for s in st})
        else:
            stamps += 2 if q.kind in PAIR_KINDS else 1
        # THE HELD PRODUCER STAMP: one more word where the wait names a producer row.
        stamps += int(q.kind in PRODUCER_KINDS and getattr(q, "producer_row", None) is not None)
    if facts is not None:
        exits = len(facts.exit_rows)
    words = stamps + exits
    if loops != LOOP_IMMEDIATE:      # any other mode runs as 'last'
        # THE LOOP CLOCK (D8, D17 THE PASS STORE): at most three words per loop with a point.
        if texts is not None:
            from .driver.loopmodes import direct_loop_words
            words += direct_loop_words(points, facts)
        else:
            words += 3 * len({q.loop_header for q in points if q.kind not in ("entry", "exit")
                              and q.loop_header is not None})
    wf = getattr(selection, "warps", None)
    if timebase == "on":
        from .driver import entry_timer_choice
        want, _why = entry_timer_choice("direct", timebase)
        words += int(bool(want) and entry)
        words += words % 2
        words += 4
    else:
        words += 2
    if wf is not None and (wf.groups or wf.counted):
        # warps.early / late (D11): the head and tail rank words.
        words += 2
    return _align(META_WORDS + words), "estimate"

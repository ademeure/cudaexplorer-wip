"""capture_mode "counters" (docs/KTIME_PLAN.md D22): per warp, the sum and the count of
(post - pre) SM clock cycles at each counted point, kept in shared memory and stored once at exit
behind the warp's lifetime record (D2.4).

The figures are SUMS AND COUNTS PER POINT, never waits and never a timeline. Each firing of a
counted point adds its (post - pre) cycles to the point's sum and one to its count; the report
divides (mean = sum / count) and converts to µs at the warp's SM clock rate, which the lifetime
record's entry and exit (clock, global timer) pairs give (lifetime.align_records).

A counted point is a span with one start row and one or more end rows (``span_of``): a bracket
(``points.marks`` {name, first, last}), a SASS block (``points.sass_blocks``) or an mbar_wait
(its spin loop, or its peeled try with each way out). A lone mark is an instant, and the other
wait kinds are not counted in this first slice (``split_points``).

For each counted point (a ``Site``) the build places these rows, holding nothing between the
pre and a post but one UR::

    before the start row   CS2R.32 Rd, SR_CLOCKLO            the pre stamp
                           R2UR URk, Rd                      held to the post in URk
    after each end row     CS2R.32 Ra+1, SR_CLOCKLO          the post stamp
                           MOV Rp, URk
                           IADD3 Rp, PT, PT, Ra+1, -Rp, RZ   Rp = post - pre (mod 2^32)
                           LDS.64 Ra, [URb+8s]               the warp's {sum, count} of slot s
                           IADD3 Ra, PT, PT, Ra, Rp, RZ      sum += post - pre
                           IADD3 Ra+1, PT, PT, Ra+1, 0x1, RZ count += 1
                           STS.64 [URb+8s], Ra
                           NOP                               waits until the store read Ra:Ra+1

Rd, Rp and the even pair Ra:Ra+1 are registers dead at their site. URk is a UR no kernel row
touches, one per point: two points never share one, because sharing needs a path proof this
slice does not build. URb, the warp's area in shared memory, is another such UR, set at entry.
The LDS and the STS use one scoreboard index that no kernel event holds at the post and no
DEPBAR names. The entry setup puts each warp's area after the kernel's own shared memory, as the
D14 ring does (model.ring_layout), and zeroes it; the exit block copies it behind the lifetime
record with LDS.128 and STG.E.128 (``exit_copy_rows``).

Where a planned point cannot be counted, the plan refuses by name (``REASONS``): one refusal names
every such point in detail.counters, and ``ktime {check: true}`` reports each as its own blocker.
A point the request reaches but the decode gave no countable span (a lone mark, another kind, a
bracket or SASS block D2.3 left untimed, an mbar_wait nothing falls into) is listed in
``not_counted`` with a stable code (``NOT_COUNTED``) and its reason.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from typing import Any, List, Optional

from ..regsite import sites as rsites
from . import epilogue as epi
from .direct import post_reruns
from .emit_law import STORE_RD_FLOOR, _root
from .facts import cfg_module
from .model import (BRACKET, CS2R_TO_R2UR_FLOOR, MARK, SASS_BLOCK, SMEM_PER_CTA_MAX,
                    SMEM_SIZE_SOURCES, SPAN_KINDS, STS_B2B, STS_DATA_FEED, UALU_RAW_STALL,
                    KtimeError, cs2r_to_iadd3_raw, ctas_per_sm, ring_layout, row_ref,
                    ur_move_to_ualu_stall)
from .points import _FALL_KINDS, _falls_straight_into

# The arches whose courier (CS2R.32 then R2UR, read at issue) and shared-memory base law are
# measured: R2UR reads its source late on sm_80/sm_89 (model.scoreboarded), and sm_90a has no
# measured R2UR -> reader floor.
COUNTER_ARCHES = ("sm_100a", "sm_103a", "sm_120a")
# The kinds a request that names no kind, no bracket and no SASS block counts.
DEFAULT_KINDS = ("mbar_wait",)
SLOT_BYTES = 8    # one {sum, count} pair of u32 words per counted point
CHUNK_BYTES = 16  # the entry zeroes and the exit copies 16 bytes a row
LIFE_WORDS = 4    # the lifetime record leads every warp's record

# Pinned stalls of the post rows. A MOV's result is read 5 cycles on (direct_rows.RESULT_FLOOR),
# so the CS2R before it needs only what the CS2R -> IADD3 floor wants beyond those 5. The
# difference IADD3 is read by the sum IADD3 two rows on: 3 + the LDS's 2 make an IADD3's 5. The
# LDS keeps 2 so the wait on its scoreboard comes 2 cycles after it (S7); the count IADD3 keeps
# STS_DATA_FEED for the store that reads its result.
MOV_RESULT = 5
DELTA_STALL = 3
LDS_STALL = 2
# The UIMAD that forms the area's base is read by the first zeroing STS 9 cycles on at most on
# every measured arch (epilogue.smem_ring_entry_rows).
UIMAD_TO_STS = 9

WHAT = ("sums and counts per point: each firing of a counted point adds its (post - pre) SM "
        "clock cycles to the point's sum and one to its count, per warp; mean = sum / count. "
        "These are not waits and not a timeline. own_cycles is the static straight-line cost of "
        "ktime's own rows on one pass: it leaves out an inner counted point's wait for its "
        "shared-memory load and every loop repeat, so a span around a loop holding K firings of "
        "counted points reads about K x (pre + post + LDS latency) high. An mbar_wait whose "
        "retry loop was not recognised times its lone TRYWAIT")

# The one measured cost (D22 22.3, on a B200). No overhead bound is promised: the share
# grows as the counted spans shrink.
COST = ("measured on one B200 kernel (D22): about 69 cycles per counted firing, pre and post "
        "together; that kernel's 220-cycle steps ran +18 % longer. A kernel with longer counted "
        "spans pays a smaller share, one with shorter spans a larger one")

# detail.reason (and detail.counters[].reason) -> the refusal code it raises.
NO_DEAD_REGISTER = "counters_no_dead_register"
NO_SCOREBOARD = "counters_no_scoreboard"
NO_SMEM = "counters_smem"
NO_UNIFORM_REGISTER = "counters_no_uniform_register"
START_SKIPPED = "counters_start_skipped"
LAST_PASS_ONLY = "counters_last_pass_only"
NO_POST_SLOT = "counters_no_post_slot"
NO_POINTS = "counters_no_points"
NOT_ON_ARCH = "counters_arch"
REASONS = {NO_DEAD_REGISTER: "ktime_no_budget", NO_SCOREBOARD: "ktime_no_budget",
           NO_UNIFORM_REGISTER: "ktime_no_budget", NO_SMEM: "ktime_smem_budget",
           START_SKIPPED: "ktime_selection", LAST_PASS_ONLY: "ktime_selection",
           NO_POST_SLOT: "ktime_selection", NO_POINTS: "ktime_selection",
           NOT_ON_ARCH: "ktime_arch"}
FIXES = {
    NO_DEAD_REGISTER: "move the span's start or end a row or two, to where fewer registers are "
                      "live, or count fewer points",
    NO_SCOREBOARD: "end the span after the kernel's wait on its pending loads, where a "
                   "scoreboard index is free, or count fewer points",
    NO_UNIFORM_REGISTER: "count fewer points (points.marks, points.kinds): each takes one UR no "
                         "kernel row touches",
    NO_SMEM: "count fewer points, launch with less dynamic shared memory, or register_mode "
             "'lower-occupancy' when the reason is the resident CTAs",
    START_SKIPPED: "start the span at a row every pass reaches by falling through into it (one "
                   "row earlier, or a NOP right after the label a branch lands on)",
    LAST_PASS_ONLY: "end the span one row earlier, before the branch back, to count every "
                    "pass, or start it at the row that branch lands on to count each run of "
                    "the loop whole",
    NO_POST_SLOT: "end the span one row earlier, before the branch or EXIT",
    NO_POINTS: "name brackets in points.marks or SASS blocks in points.sass_blocks that have "
               "one way in and one way out, or set points.kinds: [\"mbar_wait\"]; capture "
               "'lifetime' for each warp's start and end only",
    NOT_ON_ARCH: "capture 'lifetime' or 'detailed'",
}
# not_counted[].code: why a point the request reaches is not counted. The bracket and block
# codes are the plan warnings' own (warning_codes.py).
NOT_INSTANT = "mark_instant"
NOT_A_KIND = "kind_not_counted"
NOT_TIMED_BRACKET = "bracket_not_timed"
NOT_TIMED_BLOCK = "block_not_timed"
NOT_ENTERED = "mbar_wait_not_entered"
NOT_COUNTED = (NOT_INSTANT, NOT_A_KIND, NOT_TIMED_BRACKET, NOT_TIMED_BLOCK, NOT_ENTERED)
# The refusal names this many points in its sentence; detail.counters has them all.
NAMED = 6


@dataclass
class Post:
    """One end of a counted point: the rows after ``row``."""
    row: int
    r_delta: int      # Rp: post - pre
    r_pair: int       # Ra: an even pair, {sum, count}; Ra + 1 takes the post stamp first
    sb: int           # the LDS's write and the STS's read scoreboard


@dataclass
class Site:
    """One counted point: its pre before ``first`` and a post after each row of ``posts``."""
    point: Any                       # model.Point (pid, kind, pc, label, ...)
    slot: int                        # its pair: bytes 8 * slot of the warp's area
    first: int
    posts: tuple                     # (Post, ...)
    r_pre: int                       # Rd
    end_pcs: tuple = ()
    ur: Optional[int] = None         # URk, held from the pre to the posts
    # Its pre or a post sits in a divergent region (facts.divergent_rows): URk and the slot are
    # per warp, so two lane groups that run the span apart can mix their stamps (D22.3).
    lane_varying: bool = False
    # ktime's own cycles on one pass from the pre stamp to the first post's stamp, which every
    # firing's figure includes; the emitter settles it on the final layout as a SASS block's
    # constant (Emitter.emit_counter_point). None until a build emits the site.
    wait_const: Optional[int] = None

    def record(self) -> dict:
        q = self.point
        return {"slot": self.slot, "pid": q.pid, "kind": q.kind, "name": point_name(q),
                "pc": q.pc, "row": self.first, "end_pcs": list(self.end_pcs),
                "own_cycles": self.wait_const, "lane_varying": self.lane_varying,
                "pre": {"register": f"R{self.r_pre}", "ur": f"UR{self.ur}"},
                "posts": [{"row": p.row, "registers": [f"R{p.r_delta}", f"R{p.r_pair}",
                                                       f"R{p.r_pair + 1}"],
                           "scoreboard": p.sb} for p in self.posts]}


@dataclass
class CountersPlan:
    """Every counted point of one shard, the warp's area in shared memory and its entry setup."""
    sites: List[Site]
    layout: dict                     # model.ring_layout of the area
    block: tuple
    ur_base: int                     # URb
    ur_w: int                        # entry scratch: the warp's index in the CTA
    ur_t: int                        # entry scratch: the area's first byte
    r_setup: int                     # entry scratch: the thread index's courier
    entry_sb: int
    ur_rank: Optional[int] = None    # a cluster launch's CTA rank (D14.1 THE CLUSTER RANK)
    not_counted: List[dict] = field(default_factory=list)

    @property
    def bytes_per_warp(self) -> int:
        return int(self.layout["ring_bytes"])

    @property
    def chunks(self) -> int:
        return self.bytes_per_warp // CHUNK_BYTES

    @property
    def words_per_warp(self) -> int:
        return LIFE_WORDS + self.bytes_per_warp // 4

    def record(self) -> dict:
        """The plan's and the shard's ``counters`` record, which the runner decodes by."""
        lay = self.layout
        return {"what": WHAT, "bytes_per_warp": self.bytes_per_warp,
                "words_per_warp": self.words_per_warp, "ring0": lay["ring0"],
                "shmem": lay["shmem_ring"], "alloc": lay["alloc"],
                "alloc_base": lay["alloc_base"], "warps_per_cta": lay["warps_per_cta"],
                "base_ur": f"UR{self.ur_base}", "cluster_rank": self.ur_rank is not None,
                "points": [s.record() for s in self.sites],
                "not_counted": list(self.not_counted)}


# The request.

def validate_arch(arch: str) -> None:
    if arch not in COUNTER_ARCHES:
        raise KtimeError(
            "ktime_arch",
            f"capture_mode 'counters' builds for {', '.join(COUNTER_ARCHES)} only (got {arch}): "
            f"its pre stamp rides a CS2R.32 and an R2UR whose read is measured there only. "
            f"Fix: {FIXES[NOT_ON_ARCH]}", {"reason": NOT_ON_ARCH, "arch": arch})


def points_request(points):
    """The points a counters plan decodes: the request's own. With no ``kinds``, it counts
    mbar_wait, or no kind when it names a bracket or a SASS block, so an mbar_wait it never asked
    for cannot refuse the capture (entry and exit always come too, select.ALWAYS_KINDS). A
    parsed Selection stands as it is."""
    if points is None:
        return {"kinds": list(DEFAULT_KINDS)}
    # kinds: null is the key left out, not "every kind" (select.parse reads None as every kind)
    if isinstance(points, dict) and points.get("kinds") is None:
        return dict(points, kinds=[] if names_spans(points) else list(DEFAULT_KINDS))
    return points


def names_spans(points: dict) -> bool:
    """Does a request's ``points`` name a SASS block, or a bracket (a mark with first and last,
    or of kind 'bracket')?"""
    marks = points.get("marks")
    return bool(points.get("sass_blocks")) or any(
        isinstance(m, dict) and ("first" in m or "last" in m or m.get("kind") == BRACKET)
        for m in (marks if isinstance(marks, (list, tuple)) else ()))


def split_points(points) -> tuple:
    """``(entry and exit, counted, not counted)`` of a counters plan's decoded points. The
    lifetime path plans the first; the second are spans (``counts``)."""
    kept, counted, other = [], [], []
    for q in points:
        if q.kind in ("entry", "exit"):
            kept.append(q)
        elif counts(q):
            counted.append(q)
        else:
            other.append(q)
    counted.sort(key=lambda q: (span_of(q)[0], q.pid))
    return kept, counted, other


def counts(q) -> bool:
    """Is ``q`` a span this mode counts: a bracket, a SASS block or an mbar_wait?"""
    return q.kind in SPAN_KINDS or q.kind == "mbar_wait"


def span_of(q) -> tuple:
    """``(start row, end rows)``: the pre goes before the start, a post after each end. An
    mbar_wait's peeled try has an end at each way out (D9)."""
    first = q.span[0] if q.span else q.row
    if q.post_rows:
        return first, tuple(q.post_rows)
    return first, ((q.span[1],) if q.span else (q.row,))


def point_name(q) -> str:
    if q.kind == BRACKET:
        names = (q.bracket or {}).get("names") or ()
        return q.label or ", ".join(names) or f"bracket at {q.pc}"
    if q.kind == SASS_BLOCK:
        return (q.sass_block or {}).get("label") or f"SASS block at {q.pc}"
    if q.kind == MARK and q.label:
        return q.label
    return f"{q.kind} at {q.pc}"


def _skip_why(q) -> tuple:
    """``(code, why)`` of a decoded point this mode does not count."""
    if q.kind == MARK:
        return NOT_INSTANT, "a mark is an instant, not a span"
    return NOT_A_KIND, f"{q.kind} is not a kind it counts in this slice"


def not_counted_notes(points) -> List[str]:
    """One plan warning per decoded point this mode does not count (warning code not_measured).
    The brackets, SASS blocks and mbar_waits the decode left without a point have their own."""
    return [f"pid {q.pid} ({q.kind} {row_ref(q.row)}, {q.pc}) is not measured: capture_mode "
            f"'counters' counts brackets, SASS blocks and mbar_wait spans, and {_skip_why(q)[1]}"
            for q in points]


def not_counted(skipped, selection: dict, unentered, kinds) -> List[dict]:
    """``counters.not_counted``: every point the request reaches that the plan does not count,
    each with a stable ``code`` (``NOT_COUNTED``) and its ``why`` (D22.1). They are the decoded
    points of kinds it does not count (``skipped``, from ``split_points``), the brackets and SASS
    blocks D2.3 and D2.4 left without a point (their ``selection`` records), and the mbar_waits
    nothing falls into when ``kinds`` holds mbar_wait (``unentered``, PointPlan.unentered). The
    decode drops the last two with a plan warning only, so this list is where they are named."""
    out = []
    for q in skipped:
        code, why = _skip_why(q)
        out.append(_not_counted(code, q.pid, q.kind, point_name(q), q.row, q.pc, why))
    for key, kind, code in (("sass_blocks", SASS_BLOCK, NOT_TIMED_BLOCK),
                            ("marks", BRACKET, NOT_TIMED_BRACKET)):
        for rec in (selection or {}).get(key) or ():
            if rec.get("timed") or rec.get("kind", kind) != kind:
                continue
            out.append(_not_counted(code, None, kind, rec.get("name") or rec.get("label"),
                                    rec.get("first_row"), rec.get("first_pc"), rec.get("why")))
    if "mbar_wait" in kinds:
        for u in unentered:
            if u["kind"] == "mbar_wait":
                out.append(_not_counted(
                    NOT_ENTERED, None, "mbar_wait", f"mbar_wait at {u['pc']}", u["row"], u["pc"],
                    "nothing falls into its first row (every way in is a taken branch), so a "
                    "pre stamp in front of it would never run"))
    return out


def _not_counted(code, pid, kind, name, row, pc, why) -> dict:
    return {"code": code, "pid": pid, "kind": kind, "name": name, "row": row, "pc": pc,
            "why": why}


def area_bytes(n: int) -> int:
    """One warp's area for ``n`` counted points: a {sum, count} pair each, in whole chunks."""
    return CHUNK_BYTES * max(1, -(-SLOT_BYTES * n // CHUNK_BYTES))


def size_record(budget: dict, n: int) -> None:
    """The measured shard's record: the lifetime words, then the area of ``n`` points. Set on
    every finished budget, so the D11 size law weighs the record the build stores."""
    sh = next(s for s in budget["final_shards"] if not s.duration)
    sh.words_per_warp = LIFE_WORDS + area_bytes(n) // 4


def no_points(gone: List[dict]) -> KtimeError:
    """The refusal of a counters capture with nothing to count, which names why each point the
    request reaches is not counted (``not_counted``'s records, all in the item's not_counted)."""
    named = "; ".join(f"{g['name']}: {g['why']}" for g in gone[:NAMED])
    more = (f"; +{len(gone) - NAMED} more (detail.counters[0].not_counted)"
            if len(gone) > NAMED else "")
    why = ("capture_mode 'counters' found no point to count besides entry and exit: "
           + (f"{named}{more}" if gone else
              "the request names no bracket or SASS block, and the decode found no point of "
              "the kinds it counts"))
    item = {"reason": NO_POINTS, "code": REASONS[NO_POINTS], "pid": None, "kind": None,
            "name": None, "row": None, "pc": None, "fix": FIXES[NO_POINTS], "why": why,
            "not_counted": list(gone)}
    return refusal([item])


# The plan.

def plan_counters(ctx, budget: dict, succ, landings) -> CountersPlan:
    """Each counted point's registers, UR and scoreboard, the warp's area in shared memory and
    the entry setup's scratch, on the final budget of a counters plan (driver.planner._assemble).
    Sets the measured shard's ``counters`` and its record size, and the selection's records of
    the points it counts; refuses by name every point that cannot be counted, and the area that
    cannot fit, in one KtimeError. ``succ``: the row successors (cfgfacts.reuse_successors);
    ``landings``: the rows whose branch lands on each row (cfgfacts.landing_from)."""
    req, facts, arch = ctx.req, ctx.facts, ctx.arch
    lv, kit = budget["lv"], budget["kit"]
    sh = next(s for s in budget["final_shards"] if not s.duration)
    n = len(facts.texts)
    forbid = rsites.retaddr_busy(lv, rsites.retaddr_proofs(facts))
    held = held_units(sh, kit, budget.get("kit_units") or ())
    held_r = {int(u[1:]) for u in held if u[:1] == "R" and u[1:].isdigit()}
    held_bits = rsites.units_bits(lv, held)
    live = rsites.sb_live(facts.texts, facts.ctrl, succ)
    banned = rsites.depbar_indices(facts.texts)
    items: List[dict] = []
    sites: List[Site] = []
    for q in ctx.counter_points:
        site, item = _site(facts, lv, q, len(sites), forbid, held_r, live, banned, succ,
                           landings)
        if item is not None:
            items.append(item)
        else:
            sites.append(site)
    if sites:
        from .driver.cfgfacts import lane_split_rows
        split = lane_split_rows(facts, lv, ctx.block)

        def apart(row: int) -> bool:
            # A post after a BSYNC runs once its own region's lanes meet, so the BSYNC row itself
            # does not count; the row after it does, which is still split inside an outer region
            # or behind a lane that slept apart.
            if facts.roots[row] == "BSYNC":
                return row + 1 < n and row + 1 in split
            return row in split

        for site in sites:
            site.lane_varying = site.first in split or any(apart(p.row) for p in site.posts)
    # URs no kernel row touches, highest first: the base, then one per point.
    untouched = list(reversed(lv.free_units("UR", lv.busy_rows(range(n)) | held_bits)))
    ur_base = untouched[0] if untouched else None
    for k, site in enumerate(sites):
        if k + 1 < len(untouched):
            site.ur = untouched[k + 1]
        else:
            items.append(_item(NO_UNIFORM_REGISTER, facts, site.point, site.first,
                               f"{point_name(site.point)}: no UR is left that no kernel row "
                               f"touches ({len(untouched)} such UR(s), one for the area's base "
                               f"and one per point, for {len(sites)} point(s))"))
    taken_ur = {ur_base} | {s.ur for s in sites}
    # The entry setup's scratch, dead at the entry row; the setup runs before any kernel row.
    busy0 = rsites.site_units(lv, 0, "before", forbid=forbid) | held_bits
    r0 = [r for r in lv.free_units("R", busy0) if r not in held_r]
    u0 = [u for u in reversed(lv.free_units("UR", busy0)) if u not in taken_ur]
    sb0 = [i for i in range(6) if live is not None and not live[0][0] >> i & 1
           and i not in banned]
    rank = ctx.cluster is not None
    if ur_base is None or not r0 or len(u0) < 2 + rank or not sb0:
        what = ("no UR no kernel row touches for the area's base" if ur_base is None
                else "no R dead at the entry row" if not r0
                else f"{len(u0)} UR(s) dead at the entry row of the {2 + rank} it needs"
                if len(u0) < 2 + rank else "no scoreboard index free at the entry row")
        items.append(_item(NO_UNIFORM_REGISTER if ur_base is None or len(u0) < 2 + rank
                           else NO_DEAD_REGISTER if not r0 else NO_SCOREBOARD,
                           facts, None, 0, f"the entry setup of the counters' area: {what}"))
    lay = ring_layout(ctx.static_bytes, req.shmem, warps_per_cta(ctx.block),
                      area_bytes(len(ctx.counter_points)))
    why = _smem_why(facts, arch, lay, lv.budget_units.r_declared, req, ctx.cluster)
    if why is not None:
        items.append(_item(NO_SMEM, facts, None, None, why))
    if items:
        raise refusal(items)
    cp = CountersPlan(sites=sites, layout=lay, block=tuple(ctx.block), ur_base=ur_base,
                      ur_w=u0[0], ur_t=u0[1], ur_rank=u0[2] if rank else None,
                      r_setup=r0[0], entry_sb=sb0[-1],
                      not_counted=list(ctx.counter_not_counted))
    sh.counters = cp
    sh.words_per_warp = cp.words_per_warp
    selection_says(budget["selection"], cp)
    return cp


def lane_varying_notes(cp: CountersPlan) -> List[str]:
    """One plan warning (code counters_lane_varying) naming the counted points whose pre or a
    post sits in a divergent region, where two lane groups of one warp can share URk and the
    slot's read-modify-write (D22.3)."""
    sites = [s for s in cp.sites if s.lane_varying]
    if not sites:
        return []
    # quoted, so a label such as "stage #5" adds no row to the warning's parsed subjects
    named = ", ".join(json.dumps(point_name(s.point), ensure_ascii=False) for s in sites[:NAMED])
    more = f" and {len(sites) - NAMED} more" if len(sites) > NAMED else ""
    return [f"counted points {[s.point.pid for s in sites]} ({named}{more}) are inside a "
            f"divergent region: "
            f"the pre stamp's UR and the {{sum, count}} slot are per warp, so if two lane groups "
            f"of a warp run the span apart and the scheduler switches between them, a firing "
            f"can read the other group's pre stamp (a huge sum after a u32 wrap) or lose the "
            f"other group's update. A warp that runs the span converged counts it correctly; "
            f"counters.points marks each such point lane_varying"]


def selection_says(selection: dict, cp: CountersPlan) -> None:
    """The selection's mark and SASS block records as this mode has them. The register trials
    plan entry and exit alone, so shardplan._capture_selection marked every other point's record
    untimed for want of a register; a counted point's record says it is counted, in which slot,
    and one this mode does not count gives the reason not_counted gives."""
    selection["capture_mode"] = "counters"
    slot = {s.point.pid: s.slot for s in cp.sites}
    gone = {g["pid"]: g["why"] for g in cp.not_counted if g["pid"] is not None}
    for key in ("sass_blocks", "marks"):
        for rec in selection.get(key) or ():
            pid = rec.get("pid")
            if pid in slot:
                rec.pop("why", None)
                rec.update(timed=True, counted=True, slot=slot[pid])
            elif pid in gone:
                rec.update(timed=False, counted=False, why=gone[pid])


def held_units(sh, kit, kit_units) -> set:
    """The units ktime keeps across the kernel's rows, which no counter row may write: the exit
    kit's, the entry clock's home and the entry global timer."""
    out = {u for u in kit_units if isinstance(u, str)}
    urs = (kit.ur_base, None if kit.ur_base is None else kit.ur_base + 1, kit.ur_t, kit.ur_one,
           kit.ur_exit, kit.ur_clk, kit.ur_rem, kit.ur_save, kit.ur_clk_entry)
    out |= {f"UR{u}" for u in urs if u is not None}
    if kit.r_save is not None:
        out.add(f"R{kit.r_save}")
    if kit.gt_entry:
        out.add(kit.gt_entry)
    entry = next((q for q in sh.planned if q.point.kind == "entry"), None)
    if entry is not None and entry.home is not None:
        out.update(entry.home.regs)
    return out


def warps_per_cta(block) -> int:
    bx, by, bz = (tuple(int(v) for v in block) + (1, 1, 1))[:3]
    return -(-(bx * by * bz) // 32)


def _site(facts, lv, q, slot: int, forbid, held_r, live, banned, succ, landings) -> tuple:
    """``(Site, None)``, or ``(None, refusal item)`` for a point that cannot be counted."""
    first, ends = span_of(q)
    name = point_name(q)
    why = start_why(facts, first, ends, succ, landings)
    if why is not None:
        return None, _item(START_SKIPPED, facts, q, first, f"{name}: {why}")
    latch = latch_of(facts, first, ends)
    if latch is not None:
        r, t = latch
        return None, _item(LAST_PASS_ONLY, facts, q, r,
                           f"{name}: its end row {row_ref(r)} branches back to {row_ref(t)}, which "
                           f"runs straight into its start row {row_ref(first)}, so the pre stamp "
                           f"runs on every pass and the post only when the loop is left: the "
                           f"count would be the loop's runs and the sum their last passes")
    for r in ends:
        if not falls_through(facts.texts[r]):
            return None, _item(NO_POST_SLOT, facts, q, r,
                               f"{name}: it ends at {row_ref(r)} `{facts.texts[r].strip()}`, "
                               f"which never falls through, so no post can follow it")
    pre = [r for r in rsites.dead_at(lv, first, "before", forbid=forbid) if r not in held_r]
    if not pre:
        return None, _item(NO_DEAD_REGISTER, facts, q, first,
                           f"{name}: no register is dead before {row_ref(first)} for its pre "
                           f"stamp ({rsites.dead_words(0, first, 'before')})")
    posts = []
    for r in ends:
        free = [u for u in rsites.dead_at(lv, r, "after", forbid=forbid) if u not in held_r]
        pair = rsites.pair_of(free)
        rest = [u for u in free if pair is None or u not in (pair, pair + 1)]
        if pair is None or not rest:
            return None, _item(NO_DEAD_REGISTER, facts, q, r,
                               f"{name}: its post after {row_ref(r)} needs an even register "
                               f"pair and one more, and "
                               f"{rsites.dead_words(len(free), r, 'after')}")
        sbs = ([i for i in range(6) if not live[1][r] >> i & 1 and i not in banned]
               if live is not None else [])
        if not sbs:
            held = ("the control flow is incomplete, so none is proven free" if live is None
                    else "every index a kernel event may still hold there or a DEPBAR names")
            return None, _item(NO_SCOREBOARD, facts, q, r,
                               f"{name}: its post after {row_ref(r)} reads and writes shared "
                               f"memory on a scoreboard index, and {held}")
        posts.append(Post(row=r, r_delta=rest[0], r_pair=pair, sb=sbs[-1]))
    return Site(point=q, slot=slot, first=first, posts=tuple(posts), r_pre=pre[0],
                end_pcs=tuple(facts.origin(r) for r in ends)), None


def start_why(facts, first: int, ends, succ=None, landings=None) -> Optional[str]:
    """Why a pre before ``first`` would not open every pass that reaches an end, or None.

    A jump onto ``first`` lands behind the rows ktime puts in front of it (``jumps_onto``). It
    is kept only from a row that passed ``first`` and ran no post since, such as a spin loop's
    back edge, whose passes the first entry's stamp still opens. A jump from outside the span
    opens none, and one that runs after a post (a loop around the span, found by
    direct.post_reruns) makes the next post add the time since an old pre, so the sums pile up.
    And ``first`` must dominate every end."""
    cfgm = cfg_module()
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    fb = cfg.block_of[first]
    if cfg.blocks[fb][0] == first:
        jumps = jumps_onto(facts, cfg, fb)
        for b in jumps:
            if b != fb and not cfgm.dominates(facts.idoms, fb, b):
                return (f"a branch at {row_ref(cfg.blocks[b][1] - 1)} lands on its start row "
                        f"{row_ref(first)} from outside the span, behind the pre stamp")
        st = ([rsites.Site("pre", first, "before")]
              + [rsites.Site("post", r, "after") for r in ends])
        rerun = post_reruns(st, succ, {first}, landings) if jumps else None
        if rerun is not None:
            return (f"the branch at {row_ref(rerun[1])} lands on its start row {row_ref(first)} "
                    f"again after its post behind {row_ref(rerun[0])} ran (a loop around the "
                    f"span), behind the pre stamp, so each later pass would add the time since "
                    f"the first pass's pre")
    for r in ends:
        eb = cfg.block_of[r]
        if eb != fb and not cfgm.dominates(facts.idoms, fb, eb):
            return (f"a path reaches its end row {row_ref(r)} without passing its start row "
                    f"{row_ref(first)}")
    return None


def jumps_onto(facts, cfg, fb: int) -> List[int]:
    """The blocks whose edge jumps onto block ``fb``'s first row, past rows put in front of it.
    A fall to the next block is no jump: D2.3's fall kinds (points._FALL_KINDS, a BSYNC's or a
    WARPSYNC's in-order resume among them) and a system call's return, as
    facts.branch_target_rows has it."""
    sys_blocks = {cfg.block_of[c] for c in (facts.syscalls or ())}
    out = []
    for b, edges in sorted(cfg.raw_succ.items()):
        for s, kind in edges:
            fall = s == b + 1 and (kind in _FALL_KINDS
                                   or (b in sys_blocks and kind in ("call", "sys")))
            if s == fb and not fall:
                out.append(b)
    return out


def latch_of(facts, first: int, ends) -> Optional[tuple]:
    """``(end row, row it branches to)`` when an end row is the latch of a loop whose body the
    span is: it branches back to a row before ``first`` that runs straight into it (the D2.3
    latch rule, points.span_edge_why), so the pre runs on every pass and the post only after the
    last. None when no end row does."""
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    for r in ends:
        b = cfg.block_of[r]
        if cfg.blocks[b][1] - 1 != r:
            continue
        for s, _kind in cfg.raw_succ.get(b, ()):
            t = cfg.blocks[s][0]
            if t < first and _falls_straight_into(cfg, t, first, facts.roots):
                return r, t
    return None


# Rows after which nothing falls through when they are not guarded.
_NO_FALL = ("BRA", "JMP", "BRX", "JMX", "RET", "EXIT", "KILL")


def falls_through(text: str) -> bool:
    t = text.strip()
    return t.startswith("@") or _root(t) not in _NO_FALL


def _smem_why(facts, arch: str, lay: dict, regcount: int, req, cluster) -> Optional[str]:
    """Why the counters' area does not fit, by the D14 ring's rules, or None."""
    reads = sorted({src for t in facts.texts for src in SMEM_SIZE_SOURCES if src in t})
    if reads:
        return (f"the kernel reads its own shared memory size ({', '.join(reads)}), which the "
                f"counters' area would grow, so the kernel could size its own use by it")
    per_cta = SMEM_PER_CTA_MAX[arch]
    area = lay["warps_per_cta"] * lay["ring_bytes"]
    if lay["alloc"] > per_cta:
        return (f"the counters' area ({area} B per CTA) brings the CTA's shared memory to "
                f"{lay['alloc']} B, past the {per_cta} B a CTA may hold on {arch}")
    base = ctas_per_sm(arch, regcount, req.threads, lay["alloc_base"])
    after = ctas_per_sm(arch, regcount, req.threads, lay["alloc"])
    real_cluster = cluster is not None and math.prod(cluster) != 1
    if after < base and (req.register_mode != "lower-occupancy" or req.cooperative
                         or real_cluster):
        return (f"the counters' area ({area} B per CTA) lowers the resident CTAs per SM from "
                f"{base} to {after}, which would change how the kernel runs")
    return None


def _item(reason: str, facts, q, row: Optional[int], why: str) -> dict:
    return {"reason": reason, "code": REASONS[reason],
            "pid": None if q is None else q.pid, "kind": None if q is None else q.kind,
            "name": None if q is None else point_name(q), "row": row,
            "pc": None if row is None else facts.origin(row), "why": why, "fix": FIXES[reason]}


def refusal(items: List[dict]) -> KtimeError:
    """One refusal for every point that cannot be counted: the first item's code and reason,
    each item in detail.counters (check.py makes a blocker of each)."""
    head = items[0]
    named = "; ".join(it["why"] for it in items[:NAMED])
    more = f"; +{len(items) - NAMED} more (detail.counters)" if len(items) > NAMED else ""
    fixes = "; or ".join(dict.fromkeys(it["fix"] for it in items))
    return KtimeError(head["code"],
                      f"capture_mode 'counters' cannot build its counters: {named}{more}. "
                      f"Fix: {fixes}",
                      {"reason": head["reason"], "counters": items,
                       "rows": [it["row"] for it in items if it["row"] is not None]})


# The rows.

def entry_rows(cp: CountersPlan, arch: str) -> List[dict]:
    """The warp's area, pinned in front of every kernel row: its base into URb (the D14 ring's
    entry setup, epilogue.smem_ring_entry_rows), then zero stores over it."""
    sb = cp.entry_sb
    ctrl = {"s2r": lambda: epi.pinned_ctrl(epi.SETUP_SRC_STALL, yld=0, wr=sb),
            "r2ur": lambda: epi.pinned_ctrl(ur_move_to_ualu_stall(arch), yld=0, wait=1 << sb),
            "ualu": lambda: epi.pinned_ctrl(UALU_RAW_STALL)}
    rows = []
    if cp.ur_rank is not None:
        rows.append(epi._row(f"S2UR UR{cp.ur_rank}, SR_CgaCtaId", ctrl["s2r"]()))
    rows += [epi._row(text, ctrl[kind]())
             for kind, text in epi.linear_tid_ops(cp.r_setup, cp.ur_w, cp.ur_t, cp.block)]
    rows.append(epi._row(f"UMOV UR{cp.ur_t}, {hex(cp.layout['ring0'])}",
                         epi.pinned_ctrl(UALU_RAW_STALL)))
    if cp.ur_rank is not None:
        # D14.1 THE CLUSTER RANK: a cluster kernel's shared addresses carry the CTA's rank in
        # their top byte
        rows.append(epi._row(f"ULEA UR{cp.ur_t}, UR{cp.ur_rank}, UR{cp.ur_t}, 0x18",
                             epi.pinned_ctrl(UALU_RAW_STALL, yld=0, wait=1 << sb)))
    rows.append(epi._row(f"UIMAD UR{cp.ur_base}, UR{cp.ur_w}, {hex(cp.bytes_per_warp)}, "
                         f"UR{cp.ur_t}", epi.pinned_ctrl(UIMAD_TO_STS)))
    zero = [f"STS.128 [UR{cp.ur_base}{_off(off)}], RZ"
            for off in range(0, cp.bytes_per_warp, CHUNK_BYTES)]
    rows += [epi._row(t, epi.pinned_ctrl(STS_B2B if k + 1 < len(zero) else 1, yld=0))
             for k, t in enumerate(zero)]
    return rows


def pre_specs(site: Site, arch: str) -> list:
    """The pre stamp, as Emitter._place specs [(text, floor, extra)]. The R2UR keeps the stall
    a uniform reader needs (model.ur_move_to_ualu_stall, at least direct_rows.UR_READ_FLOOR), so
    a post right behind reads the new stamp whatever the span holds."""
    return [(f"CS2R.32 R{site.r_pre}, SR_CLOCKLO", CS2R_TO_R2UR_FLOOR, None),
            (f"R2UR UR{site.ur}, R{site.r_pre}", ur_move_to_ualu_stall(arch), None)]


def post_specs(cp: CountersPlan, site: Site, post: Post, arch: str) -> list:
    """One post, as Emitter._place specs: the stamp, the difference, and the slot's {sum,
    count} read, bumped and written back, the scoreboard waited on before a kernel row."""
    a, d, sb = post.r_pair, post.r_delta, post.sb
    addr = f"[UR{cp.ur_base}{_off(SLOT_BYTES * site.slot)}]"
    return [(f"CS2R.32 R{a + 1}, SR_CLOCKLO", max(1, cs2r_to_iadd3_raw(arch) - MOV_RESULT), None),
            (f"MOV R{d}, UR{site.ur}", MOV_RESULT, None),
            (f"IADD3 R{d}, PT, PT, R{a + 1}, -R{d}, RZ", DELTA_STALL, None),
            (f"LDS.64 R{a}, {addr}", LDS_STALL, {"wr": sb}),
            (f"IADD3 R{a}, PT, PT, R{a}, R{d}, RZ", 1, {"wait": 1 << sb}),
            (f"IADD3 R{a + 1}, PT, PT, R{a + 1}, 0x1, RZ", STS_DATA_FEED, None),
            (f"STS.64 {addr}, R{a}", STORE_RD_FLOOR, {"rd": sb}),
            ("NOP", 1, {"wait": 1 << sb})]


def emit_sites(em, cp: CountersPlan, arch: str) -> None:
    """Every counted point's pre and posts (Emitter.emit_counter_point)."""
    for site in cp.sites:
        em.emit_counter_point(site.first, pre_specs(site, arch),
                              [(p.row, post_specs(cp, site, p, arch)) for p in site.posts],
                              site)


def exit_copy_rows(cp: CountersPlan, kit) -> List[dict]:
    """Behind the lifetime record's store, by the lane that stored it (``kit.p``): the warp's
    area, one LDS.128 and one STG.E.128 per 16 bytes, into record words 4 on. Scheduled: the
    scheduler of record puts the waits between them."""
    q = kit.r_banks[0][0]
    rows = []
    for c in range(cp.chunks):
        rows.append(epi._row(f"@P{kit.p} LDS.128 R{q}, [UR{cp.ur_base}{_off(CHUNK_BYTES * c)}]"))
        rows.append(epi._store_row(kit, 128, LIFE_WORDS + 4 * c, q))
    for r in rows:
        r["attrs"] = epi.EXIT_YIELD_ATTR[epi.EXIT_YIELD_FREE_WARP]
    return rows


def _off(v: int) -> str:
    return epi._imm(v) if v else ""


# The run.

def pairs(words, n: int) -> List[tuple]:
    """``[(sum, count)]`` of ``n`` points from a record's words past the lifetime four."""
    return [(int(words[2 * s]), int(words[2 * s + 1])) for s in range(n)]


def encode(sums_counts) -> bytes:
    """A warp's area as the exit copy stores it (tests): the pairs, zero-padded to 16 bytes."""
    raw = b"".join(struct.pack("<2I", s & 0xffffffff, c & 0xffffffff) for s, c in sums_counts)
    return raw + bytes(-len(raw) % CHUNK_BYTES)


def document(rec: dict, records, clock: Optional[dict]) -> dict:
    """``doc["counters"]``: sums and counts per point, per SM and per warp slot, from the
    reference launch's records (``lifetime.decode``'s ``counter_words``). µs are at each warp's
    SM rate where the lifetime fit measured one, else the common rate."""
    sites = rec["points"]
    n = len(sites)
    body = (clock or {}).get("body")
    sm_ghz = {s["smid"]: s["ghz"] for s in (clock or {}).get("per_sm") or ()
              if s.get("ghz")}
    points = [{"slot": s["slot"], "pid": s["pid"], "kind": s["kind"], "name": s["name"],
               "pc": s["pc"], "end_pcs": s["end_pcs"], "own_cycles": s.get("own_cycles"),
               # None: a capture from before the plan recorded it, so unknown, not "no"
               "lane_varying": s.get("lane_varying"), "count": 0, "sum_cycles": 0, "sum_us": 0.0, "warps": 0} for s in sites]
    per_sm, warps = {}, []
    for wid in sorted(records):
        r = records[wid]
        words = r.get("counter_words") or ()
        if not r.get("exit_id") or len(words) < 2 * n:
            continue
        got = pairs(words, n)
        ghz = sm_ghz.get(r["smid"], body)
        warps.append({"warp": wid, "smid": r["smid"], "sum_cycles": [s for s, _c in got],
                      "count": [c for _s, c in got]})
        sm = per_sm.setdefault(r["smid"], {
            "smid": r["smid"], "ghz": ghz, "warps": 0,
            "points": [{"slot": s, "count": 0, "sum_cycles": 0, "sum_us": 0.0}
                       for s in range(n)]})
        sm["warps"] += 1
        for s, (total, count) in enumerate(got):
            for into in (points[s], sm["points"][s]):
                into["count"] += count
                into["sum_cycles"] += total
                into["sum_us"] = (into["sum_us"] + total / ghz / 1e3
                                  if ghz and into["sum_us"] is not None else None)
            points[s]["warps"] += bool(count)
    for p in points:
        c = p["count"]
        p["mean_cycles"] = round(p["sum_cycles"] / c, 1) if c else None
        p["mean_us"] = (round(p["sum_us"] / c, 6) if c and p["sum_us"] is not None else None)
        if p["sum_us"] is not None:
            p["sum_us"] = round(p["sum_us"], 6)
    for sm in per_sm.values():
        for p in sm["points"]:
            if p["sum_us"] is not None:
                p["sum_us"] = round(p["sum_us"], 6)
    return {"what": WHAT,
            "unit": "SM clock cycles; µs at each warp's SM clock rate (clock.per_sm), else the "
                    "common rate",
            "own_cycles": "ktime's own cycles between a point's pre and post stamps on one pass, "
                          "included in every firing's figure: a static straight-line count "
                          "(what says what it leaves out)",
            "wrap": "each warp's sum is a u32: exact while it stays under 2^32 cycles",
            "cost": COST,
            "points": points, "per_sm": [per_sm[k] for k in sorted(per_sm)],
            "warps": warps, "not_counted": list(rec.get("not_counted") or ())}


def headline(section: dict) -> str:
    return (f"Sums and counts per point · {len(section['points'])} point(s) · "
            f"{len(section['warps'])} warps")

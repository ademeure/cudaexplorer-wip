"""ktime's data model: the one vocabulary every ktime module shares.

This file owns the types; the stages own the logic (plan, regplan, emit, epilogue, shard,
runner, merge, attribute, report). Kinds, storage classes and refusal codes are closed
vocabularies: extend them here, never inline.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from rsi_core.arches import ALL_ARCHS

from .regcount import resident_ctas
from .reuse import (  # noqa: F401 - re-exported: model is the shared vocabulary
    gpr_sources, learn_ports, port_map, producer_keys, reuse_flow, reuse_keys,
    reuse_windows, schema_producer_keys,
)
from .warning_codes import (  # noqa: F401
    PROVENANCE_VERSION, SEVERITY_CYCLES, SEVERITY_INFO, SEVERITY_PRECISION, WARNING_CODES,
    Warning, code_warning, coded_has_provenance, coded_warnings, dedupe_warnings,
    parse_provenance, retired_warning, warning_names_point,
)

SCHEMA = "kernelscope/ktime@1"
BUF_MAGIC = 0x4D49544B  # little-endian u32 whose BYTES read b"KTIM"
BUF_VERSION = 1
# Per-warp record layouts this decoder reads: @1 is meta, clock words and exit-block
# words; @2 adds the entry global timer's word. Lifetime capture has its own 16-byte
# record. The runner refuses an unknown layout, so a newer build never decodes wrongly.
RECORD_LAYOUT_DETAILED_V1 = "ktime-detailed@1"
RECORD_LAYOUT_DETAILED_V2 = "ktime-detailed@2"
RECORD_LAYOUT_LIFETIME = "ktime-lifetime@1"
# The lifetime record, then a {sum, count} word pair per counted point (counters.py).
RECORD_LAYOUT_COUNTERS = "ktime-counters@1"
RECORD_LAYOUTS = (RECORD_LAYOUT_DETAILED_V1, RECORD_LAYOUT_DETAILED_V2,
                  RECORD_LAYOUT_LIFETIME, RECORD_LAYOUT_COUNTERS)

# Words per warp slot ahead of the clocks: smid, exit_id, flags and the warp's global index
# (the record's identity when the slot does not say which warp wrote it).
META_WORDS = 4
# The header word the exit block bumps with one atomic per storing warp when its slot is not
# known in advance (an SM filter, a cap); a warp whose old value was >= warp_slots stored
# nothing.
HEADER_COUNT_WORD = 5
# Arches where the slot atomic's ALU -> ATOM feed floor is silicon-measured; a counted warp
# filter refuses elsewhere.
ATOMIC_FEED_MEASURED = ("sm_100a",)
# Bytes before warp slot 0: 32, so slots are 32-byte aligned for 256-bit stores. A
# counted SM-range filter puts its per-SM counter table right after the header.
FILE_HEADER = 32
# SM clock (GHz) per arch for the entry order when no warp pair calibrates it
# (no ramp and no throttle inside the kernel).
SM_GHZ_NOMINAL = {"sm_100a": 1.965, "sm_103a": 2.032, "sm_120a": 2.343}


def clock_wrap_s(arch: Optional[str]) -> Optional[float]:
    """Seconds until 32-bit SR_CLOCKLO wraps at the nominal clock; None without a nominal."""
    ghz = SM_GHZ_NOMINAL.get(arch or "")
    return None if not ghz else 2 ** 32 / (ghz * 1e9)


def clock_wrap_text(arch: Optional[str]) -> str:
    """The artifact's ``clock.wrap`` sentence: seconds at the nominal clock, else cycles."""
    s = clock_wrap_s(arch)
    if s is None:
        return ("entry-relative mod 2^32 (exact while one warp's span is "
                f"under 2^32 cycles; no nominal clock for {arch} puts that "
                "in seconds)")
    return (f"entry-relative mod 2^32 (exact under ~{s:.2f} s per warp at "
            f"{arch}'s nominal {SM_GHZ_NOMINAL[arch]} GHz)")


# SR_GLOBALTIMERLO's tick in ns (its low five bits are always zero).
GLOBALTIMER_TICK_NS = 32
# Ticks other than 32 ns: L4 and A100 step 1024 ns (measured); H100 steps 32 like
# Blackwell; sm_75 is unmeasured and takes the coarser.
GLOBALTIMER_TICK_NS_BY_ARCH = {"sm_75": 1024, "sm_80": 1024, "sm_89": 1024}


def globaltimer_tick_ns(arch) -> int:
    """SR_GLOBALTIMERLO's tick on ``arch`` (ns)."""
    return GLOBALTIMER_TICK_NS_BY_ARCH.get(arch or "", GLOBALTIMER_TICK_NS)


# Warp groups: ``unit`` is what "first M" counts, ``by`` which stamp orders the warps
# (``launch``: linear CTA id, what an over-budget ``by: entry`` resolves to).
WARP_UNITS = ("warp", "cta")
WARP_ORDERS = ("entry", "exit", "launch")
FLAG_SENTINEL_ZERO = 1  # artifact: clock 0 on a sentinel point = unfired


def initial_batch_launches(measurement_shards: int, duration_shards: int) -> dict:
    """The runner's launches per cubin, diagnostics and retries excluded. Base counts in both
    categories; a plan assumes every variant builds."""
    variants = 1 + measurement_shards + duration_shards
    return dict(base=2, warmup=variants, non_warmup=variants, total=2 * variants)


POINT_KINDS = ("entry", "exit", "sb_wait", "mbar_wait", "bar", "region")
# One ``__sass__`` block instance, timed from its first row to the slot after its last.
# Exists only when ``points.sass_blocks`` names it, and survives every filter.
SASS_BLOCK = "sass_block"
# A named instant, one clock read before its row (after it on a branch target). A mark
# on a row that already holds a point names that point's first stamp instead.
MARK = "mark"
# A named span, timed like a SASS block.
BRACKET = "bracket"
# Kinds timed as a span: a pre stamp before the first row, a post after the last.
SPAN_KINDS = (SASS_BLOCK, BRACKET)
# Kinds that exist only because the caller named them: pinned, never dropped or filtered.
NAMED_KINDS = (SASS_BLOCK, MARK, BRACKET)
# Emitter.op_owner of an s7_nop NOP: no point's and not the frame's (it writes and waits nothing).
S7_NOP_OWNER = "s7_nop"
# Emitter.op_owner of a direct point's held producer stamp is ("prod", pid), apart from the
# point's own pid, so the degrade can drop that stamp alone and keep the exposed wait.
PRODUCER_OWNER = "prod"


def producer_owner(pid: int) -> tuple:
    """Emitter.op_owner of the held producer stamp of point ``pid``."""
    return (PRODUCER_OWNER, int(pid))


def producer_owner_pid(owner) -> Optional[int]:
    """The pid whose held producer stamp ``owner`` names, or None for any other owner."""
    if isinstance(owner, tuple) and len(owner) == 2 and owner[0] == PRODUCER_OWNER:
        return owner[1]
    return None


# Request bounds.
MAX_MARKS = 256
MARK_NAME_MAX = 80
# Where a mark came from: the SASS pane, a CUDA ``__mark__("name");``, or a block directive.
MARK_SOURCES = ("sass", "cuda", "block")
# How the serve placed a mark (echoed, never decided by the engine): ``check`` was
# re-anchored by shape only and shows a badge until the user confirms it.
MARK_STATUSES = ("placed", "moved", "check")
# ``points.opcodes`` globs on a producer's printed opcode (``LDG.E.128*``).
MAX_OPCODE_GLOBS = 32
OPCODE_GLOB_MAX = 40
OPCODE_GLOB_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._*?")
# Which producers of a wait ``points.opcodes`` is matched against, the default
# first. "own": an mbarrier wait's arrives on its barrier (all of its producers when none was
# found), and, on each scoreboard a scoreboard or BAR wait waits on, the producers proven to
# arm that scoreboard (all of its producers when none is). "any": every producer, the older
# rule.
OPCODE_RULES = ("own", "any")
# What a point waits on (from producer attribution). ``points.classes`` keeps a point
# when any of its classes is named; an empty list is every class.
POINT_CLASSES = ("global-load", "shared-load", "constant-load",
                 "local-load", "texture", "mma", "mbarrier", "barsync",
                 "branch", "store", "other")
# How a loop-resident point is stored.
LOOP_LAST = "last"            # the home holds the last firing (default)
LOOP_IMMEDIATE = "immediate"  # every firing goes to a ring in the buffer
LOOP_RING = "ring"            # Early + recent into a per-warp ring
LOOP_RING_EARLY = "early"     # Keep early batches, clamp & overwrite last slot
RING_LOOP_MODES = (LOOP_RING, LOOP_RING_EARLY)
LOOP_MODES = (LOOP_LAST, LOOP_IMMEDIATE, LOOP_RING, LOOP_RING_EARLY)

# Ring backing storage & point scope.
RING_STORAGE_SMEM = "smem"
RING_STORAGE_GLOBAL = "global"
RING_STORAGES = (RING_STORAGE_SMEM, RING_STORAGE_GLOBAL)
RING_STORAGE_DEFAULT = RING_STORAGE_SMEM
RING_SCOPE_LOOPS = "loops"
RING_SCOPE_ALL = "all"
RING_SCOPES = (RING_SCOPE_LOOPS, RING_SCOPE_ALL)
RING_SCOPE_DEFAULT = RING_SCOPE_LOOPS
RING_POLICY_EARLY_RECENT = "early+recent"
RING_POLICY_EARLY = "early"
GLOBAL_RING_MAX_BYTES = 1 << 20
# Arches that support direct UR-based global stores ``STG.E.* [RZ.U32+UR]`` and ``[R.U32+UR]``
# (including sm_103a, where plain [R.64+imm] requires desc[UR] but [RZ.U32+UR] works directly).
UR_BASE_STG_ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")


def global_ring_plans_on(arch) -> bool:
    """Can a ring or exit store address global memory via ``[RZ.U32+UR]`` on ``arch``?"""
    return arch in UR_BASE_STG_ARCHES
# Loops "stats" (first + last) and "totals" (first + last + sum & worst)
# were removed. A request naming one refuses with LOOP_REMOVED_CODE; a saved choice falls back to
# "last", which records each loop's start clock and iteration count instead.
LOOP_REMOVED = ("stats", "totals")
LOOP_REMOVED_CODE = "ktime_loop_mode_removed"


def loop_removed_text(mode) -> str:
    """The words of a refusal of a removed loop mode, and of a saved choice's note."""
    name = {"stats": "first + last", "totals": "first + last + sum & worst"}.get(str(mode), "")
    return (f"loops '{mode}'{f' ({name})' if name else ''} was removed: 'last' (the default) now "
            f"records each loop's start clock and iteration count, so the Warp timeline shows "
            f"how long the iterations before the last one took")
# What a wait point measures.
LATENCY_EXPOSED = "exposed"   # post - pre: the cycles the warp stood still
LATENCY_TOTAL = "total"       # also post - a producer stamp: issue-to-consume latency
LATENCY_TOTAL_GLOBAL = "total-global"  # total for global-load producers only
LATENCY_MODES = (LATENCY_EXPOSED, LATENCY_TOTAL, LATENCY_TOTAL_GLOBAL)
# The latency default of every surface (CLI, serve, MCP, op schema, launch pane; pinned by
# tests/test_ktime_defaults.py). Its producer stamps are the first thing a short budget
# drops, so it never refuses where ``exposed`` would not.
LATENCY_DEFAULT = LATENCY_TOTAL_GLOBAL
# The producer classes a latency mode stamps; None = every producer.
LATENCY_PRODUCER_CLASSES = {LATENCY_TOTAL: None,
                            LATENCY_TOTAL_GLOBAL: ("global-load",)}

# Ring entries per immediate point; a power of two (the address math masks with it).
RING_ENTRIES = 16

# How many loop points store every firing is a budget outcome: free URs, scoreboards and
# readback, in rank order; ``points.force`` names those that come first.

# The shared-memory ring.
# Ring bytes per warp (a power of two). The default is the largest that keeps the
# launch's resident CTAs per SM; an explicit size is halved by the residency rule.
RING_BYTES = 512
RING_MIN_BYTES = 64
# The largest ring: 128 KiB per warp, the widest power of two under the per-CTA maximum.
RING_MAX_BYTES = 131072
RING_BATCH_MAX_WORDS = 8
# The scheduler's own floors for the ring rows (sm_100a): MOV/LEA/CS2R -> STS data, uniform
# op -> STS address, STS -> STS, and two independent uniform ops.
STS_DATA_FEED = 5
STS_UADDR_FEED = 6
STS_UADDR_FEED_BY_ARCH = {"sm_90a": 7}
STG_CS2R_FEED_BY_ARCH = {"sm_120a": 12}
STG_MOV_FEED_BY_ARCH = {"sm_103a": 7}
STG_LEA_FEED = 9
STG_LEA_FEED_BY_ARCH = {"sm_103a": 14}
STS_B2B = 4
STG_B2B = 4
UNIFORM_PAIR_STALL = 2


def ring_data_feed(arch: Optional[str], *, is_global: bool = False,
                   src: str = "cs2r") -> int:
    """Exact scheduler floor from batch producer to ``STS`` or ``STG.E [RZ+UR]``."""
    if not is_global:
        return STS_DATA_FEED
    if src == "lea":
        return STG_LEA_FEED_BY_ARCH.get(arch or "", STG_LEA_FEED)
    if src == "mov":
        return STG_MOV_FEED_BY_ARCH.get(arch or "", 5)
    return STG_CS2R_FEED_BY_ARCH.get(arch or "", 5)


def ring_uaddr_feed(arch: Optional[str], *, kind: str = "ulop3",
                    is_global: bool = False) -> int:
    """Exact scheduler floor from uniform address producer to ``STS`` / ``STG [RZ+UR]``."""
    a = arch or ""
    if kind == "uimad":
        if is_global and a in ("sm_100a", "sm_103a"):
            return 12
        return 6 if a == "sm_90a" else 9
    if kind == "uiadd3":
        return 9
    return STS_UADDR_FEED_BY_ARCH.get(a, 9)


def ring_fold_raw_stalls(arch: Optional[str]) -> tuple:
    """``(iadd3_to_vimnmx, vimnmx_to_lea)`` exact RAW floors for the packed 2-word fold."""
    a = arch or ""
    if a == "sm_90a":
        return (6, 8)
    if a == "sm_103a":
        return (4, 4)
    if a == "sm_120a":
        return (5, 5)
    return (6, 4)


def cs2r_to_iadd3_raw(arch: Optional[str]) -> int:
    """Exact RAW floor for ``CS2R R_pre/R_post -> IADD3``."""
    a = arch or ""
    if a in ("sm_90a", "sm_103a"):
        return 6
    if a == "sm_120a":
        return 7
    return 5


def cs2r_to_iadd3_waw(arch: Optional[str]) -> int:
    """Exact WAW floor for ``CS2R R_pre -> IADD3 R_pre, R_post, -R_pre``."""
    return 15 if (arch or "") in ("sm_90a", "sm_100a") else (6 if arch == "sm_103a" else 7)


def vimnmx_to_lea_waw(arch: Optional[str]) -> int:
    """Exact WAW floor for ``VIMNMX R -> LEA R`` (sm_90a WAW is 15 cycles)."""
    return 15 if (arch or "") == "sm_90a" else 4
# THE PACKED BRACKET: a 2-word batch stores a bracket as [tag | wait << 8, post]. The tag
# keeps the low 8 bits of word 0, so a packed ring names at most 255 batches; the wait keeps 24
# bits and saturates at RING_WAIT_MAX, which the reader reports as saturated, not as a number.
RING_TAG_BITS = 8
RING_PACKED_TAGS = (1 << RING_TAG_BITS) - 1
RING_WAIT_MAX = (1 << (32 - RING_TAG_BITS)) - 1
# The pinned stall of the fold's IADD3 and VIMNMX, each read by the next fold row. The scheduler
# of record answers 5 or 6 for both pairs on sm_90a, sm_100a, sm_103a and sm_120a; 7 is the
# largest IADD3 answer direct capture pins (direct_rows.RESULT_FLOOR). The LEA feeds the STS at
# STS_DATA_FEED.
RING_FOLD_STALL = 7
# Shared memory: the 1 KiB system area sits first; allocation is in 128-byte units.
SMEM_SYSTEM_BYTES = 1024
SMEM_ALLOC_UNIT = 128
# Per SM and per CTA, system area included. sm_100a, sm_103a, sm_90a and
# sm_120a's per-CTA maximum are silicon-checked; the rest come from the CUDA guide. The
# per-SM figure is the largest L1/shared split: the worker sets no carveout preference, so
# the driver picks the smallest split reaching the best occupancy. A worker that pins a
# carveout would have to lower this.
SMEM_PER_SM = {"sm_75": 65536, "sm_80": 167936, "sm_89": 102400,
               "sm_90a": 233472,
               "sm_100a": 233472, "sm_103a": 233472, "sm_120a": 131072}
SMEM_PER_CTA_MAX = {"sm_75": 65536, "sm_80": 167936, "sm_89": 102400,
                    "sm_90a": 233472,
                    "sm_100a": 233472, "sm_103a": 233472,
                    "sm_120a": 102400}
# The driver's limit without MAX_DYNAMIC_SHARED_SIZE_BYTES is 48 KB of static plus dynamic
# shared memory; the worker opts in whenever a launch passes it (KernelBox's kbox_smem_opt_in),
# so a ring past it fits up to the per-CTA maximum.


def smem_per_block_max(arch) -> Optional[int]:
    """cudaDevAttrMaxSharedMemoryPerBlockOptin on ``arch``: the static + dynamic bytes one
    block may use once opted in. That is the per-CTA maximum less the 1 KiB the driver keeps
    per block from sm_80 on (sm_75 keeps none). None for an arch the table lacks, never a
    neighbour's figure."""
    from rsi_core.arches import ARCH_ALIAS, canonical_arch
    a = canonical_arch(arch) if isinstance(arch, str) else None
    a = ARCH_ALIAS.get(a, a)
    per_cta = SMEM_PER_CTA_MAX.get(a)
    if per_cta is None:
        return None
    return per_cta - (0 if a == "sm_75" else SMEM_SYSTEM_BYTES)
# Arches whose dynamic-base law is measured (D = the section size, 0x400 with none; the
# allocation is 1024 + align_up(D - 1024 + dynamic, 128)): sm_100a, sm_103a,
# sm_90a and sm_120a (analysis/reliability_step1). Not sm_89: an L4 has no system area in
# the window, so the ring's offsets would be wrong.
SMEM_BASE_MEASURED = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
# Of those, arches measured only for kernels with a .nv.shared section; a section-free cubin
# refuses the ring there. None today: probe A0 (analysis/reliability_step1/nosec_probe.py)
# measured section-free kernels on sm_90a and sm_120a too (CUDA 13.4 gives a kernel
# that uses no shared memory no section, so most loop kernels have none).
SMEM_BASE_SECTION_ONLY = ()


def ring_plans_on(arch) -> bool:
    """Can ``loops="ring"`` plan on ``arch`` at all (``SMEM_BASE_MEASURED``)? Advice that
    suggests the ring asks this first."""
    return arch in SMEM_BASE_MEASURED


# How a kernel reads its own shared size: it may size scratch from the grown allocation.
SMEM_SIZE_SOURCES = ("SR_SMEMSZ", "c[0x0][0x16c]")
def ring_layout(static_bytes: int, shmem: int, warps_per_cta: int,
                ring_bytes: int) -> dict:
    """The one place the ring's bytes are computed.

    ``static_bytes``: the .nv.shared section size (0 without); ``shmem``: the caller's dynamic
    bytes. Returns ``s_eff`` (the dynamic base D), ``ring0`` (first ring, aligned),
    ``shmem_ring`` (the ring launch's dynamic bytes), ``alloc`` (system area included) and
    ``alloc_base`` for the caller's launch."""
    s_eff = static_bytes if static_bytes > 0 else SMEM_SYSTEM_BYTES
    ring0 = -(-(s_eff + shmem) // ring_bytes) * ring_bytes
    shmem_ring = ring0 + warps_per_cta * ring_bytes - s_eff
    return {"s_eff": s_eff, "ring0": ring0, "shmem_ring": shmem_ring,
            "alloc": smem_alloc(static_bytes, shmem_ring),
            "alloc_base": smem_alloc(static_bytes, shmem),
            "ring_bytes": ring_bytes, "warps_per_cta": warps_per_cta}


def smem_alloc(static_bytes: int, shmem: int) -> int:
    """The shared bytes one CTA allocates, system area included (the base law above):
    ``static_bytes`` is the .nv.shared section's size (0 without one), ``shmem`` the dynamic
    bytes."""
    s_eff = static_bytes if static_bytes > 0 else SMEM_SYSTEM_BYTES
    user = s_eff - SMEM_SYSTEM_BYTES + shmem
    return SMEM_SYSTEM_BYTES + -(-user // SMEM_ALLOC_UNIT) * SMEM_ALLOC_UNIT


def ring_rings(block, warp_filter=None) -> tuple:
    """``(rings per CTA, select_warp)``. Only ``warp_in_cta`` records fewer warps of a
    CTA than it has: its warp's ring plus one dummy ring the other warps write (the exit copy
    is filter-gated). CTA filters record all or none, and counted or group filters choose at
    the exit, after the rings were written, so they keep one ring per warp."""
    bx, by, bz = (tuple(int(v) for v in block) + (1, 1, 1))[:3]
    wpb = -(-(bx * by * bz) // 32)
    k = getattr(warp_filter, "warp_in_cta", None)
    if k is None or wpb <= 1:
        return wpb, None
    if not 0 <= int(k) < wpb:
        raise KtimeError("ktime_selection",
                         f"warps.warp_in_cta={k} is outside the block: it "
                         f"has {wpb} warp(s), 0..{wpb - 1}")
    return 2, int(k)


def ctas_per_sm(arch: str, regcount: int, threads: int, alloc: int) -> int:
    """Resident CTAs per SM for CTAs of ``alloc`` shared bytes (regcount.resident_ctas)."""
    return resident_ctas(arch, regcount, threads, smem_ctas(arch, alloc))


def smem_ctas(arch: str, alloc: int) -> int:
    """CTAs per SM the largest shared-memory split holds at ``alloc`` bytes per CTA; an arch the
    table lacks reads as sm_100a's."""
    return SMEM_PER_SM.get(arch, SMEM_PER_SM["sm_100a"]) // max(1, alloc)


# Capture shapes.
SHAPE_SINGLE = "single"      # one CS2R (entry/exit/region)
SHAPE_BRACKET = "bracket"    # pre CS2R / post CS2R around the wait row
SHAPE_WAITMOVE = "waitmove"  # two fetches, the wait moves to the second

# The point kinds that measure a wait with a pair of stamps.
WAIT_KINDS = ("sb_wait", "mbar_wait", "bar")

# why a selected wait point kept one stamp of its pair, so its exposed wait is not
# measured. The plan's dispositions store the key (``wait_lost``), and
# ktime_coverage.WAIT_LOST_WHY words it for the reader. "one_stamp" is any other cause.
WAIT_LOST_CAUSES = ("branch_target", "branch_target_release", "control_flow", "reuse",
                    "chain_broken", "ring_arrival", "one_stamp")
# The causes whose stamp sits behind a row a branch lands on: a NOP right after the label can
# take that landing (Point.nop_fix).
BRANCH_LOST_CAUSES = ("branch_target", "branch_target_release")


# The ring's refusal when no scoreboard index can serve its stores (driver/smemring.py). The
# register search reads it: no register declaration changes it.
RING_NO_SCOREBOARD = "no scoreboard can serve the ring"


def branch_target_cause(kind: str, text: str) -> str:
    """The WAIT_LOST_CAUSES key for a wait point a branch lands on, which keeps only the
    stamp behind its row. A bar point on a deferred BAR (defers_barrier) keeps its stamp behind a
    NOP the barrier holds, so that stamp reads the barrier's release."""
    if kind == "bar" and defers_barrier(text):
        return "branch_target_release"
    return "branch_target"


def branch_target_note(cause: str, nop_fix: bool, producer: bool = False) -> str:
    """The point note's clause for a wait point a branch lands on, said by every capture
    path that keeps only the stamp behind the row there. ``cause``: branch_target_cause's key.
    ``nop_fix``: Point.nop_fix, the row is the person's own and a NOP can take the landing.
    No path places the stamp before the row there, because the branch would skip it, so the
    note says "would be skipped". ``producer``: the point holds a producer stamp,
    which times the producer as well and can give a total, so the note does not say
    that only the end of the wait is timed."""
    text = ("the exposed wait is not measured: a branch lands on this row, where a stamp before "
            "it would be skipped")
    if not producer:
        text += ", so only " + ("the barrier's release is timed"
                                if cause == "branch_target_release"
                                else "the end of the wait is timed")
    if nop_fix:
        text += (" (workaround: in the __sass__ block, put a NOP right after the label the "
                 "branch lands on, so that it lands on the NOP)")
    return text

# Request vocabularies the validators and the op schema read.
WAIT_SHAPES = ("auto", SHAPE_BRACKET, SHAPE_WAITMOVE)   # auto picks per point
STORE_WIDTHS = ("auto", "128", "256")                   # Exit-block stores
# Exit-block store hints: evict-first marks every exit store, evict-last only the 256-bit ones (epilogue._stg)
STORE_CACHES = ("normal", "evict-first", "evict-last")
CAPTURE_MODES = ("detailed", "lifetime", "hang", "probe", "direct", "counters")
# The modes whose record leads with the lifetime record, planned and built by its path:
# "counters" adds its {sum, count} pairs behind it.
LIFETIME_RECORD_MODES = ("lifetime", "counters")
# ``dual_copy`` (direct with a warp filter): "auto" builds the dual copy and falls back to
# the single copy when it refuses, "on" makes its refusal the build's, "off" builds the single
# copy with its discard slot.
DUAL_COPY_MODES = ("auto", "on", "off")
# ``ur_capture``: ``auto`` takes a direct CS2UR home where the schema has the opcode;
# ``courier`` keeps CS2R + R2UR everywhere.
UR_CAPTURE_MODES = ("auto", "courier")

STORAGE_R = "R"    # CS2R.32 direct, value stays in R until exit
STORAGE_UR = "UR"  # CS2R.32 -> free R -> R2UR, or CS2UR.32 straight in (Home.direct)
STORAGE_RING = "ring"  # CS2R.32 into a batch register, STS to the smem ring
# capture_mode "direct": the stamp is stored at once; the exit block stores nothing for it.
STORAGE_STORE = "store"

REFUSALS = (
    "ktime_call_rel", "ktime_cfg_unresolved", "ktime_liveness_poisoned",
    "ktime_no_budget", "ktime_sched_verify", "ktime_identity_gate",
    "ktime_lane_divergent_strict", "ktime_loop_immediate_budget",
    "ktime_loop_mode_removed",  # Loops "stats" / "totals" were removed
    "ktime_ring_budget",      # A loop exists but no loop point could take the ring
    "ktime_smem_budget",      # The ring or the counters' area cannot fit the allocation
    "ktime_exit_block",      # no unguarded EXIT row can host the store block
    "ktime_param_append_unsupported", "ktime_arch",
    "ktime_selection",       # the caller's point selection cannot be met
    "ktime_run_failed",      # a GPU dispatch did not run or did not match
    "ktime_instrumented_fault",  # an instrumented copy faulted where the unedited kernel ran clean
    "ktime_kernel_overrun",  # the kernel wrote into the guard in front of the record
    "ktime_dispatch_expand",  # a generated fill over the expansion cap with no sha
    "ktime_launch_mismatch",  # launch differs from the baked shape
    "ktime_param_cap",        # no room for the tool's pointer under kernelParams
    "ktime_probe_source",     # the source cannot take the probe
    "ktime_setmaxnreg_editor",  # the SASS editor's check refuses the kernel's rows
    "ktime_edit_fault",       # ktime's own edit holds a row that cannot be assembled
)

# The direct UR capture: ``CS2UR URd, SR_CLOCKLO``, found in the arch's schema by
# content (a CS2UR variant writing a UR from a source table naming SR_CLOCKLO), never by key:
# the trees name it CS2UR_UR_SR or CS2UR_UR_CONST. Only sm_120a has it.
# Silicon (sm_120a): a uniform reader sees the stamp from 4 cycles and a vector reader
# from 6 (the old value before); CS2UR -> CS2UR is exactly the pinned stall, with no 2-cycle
# floor like CS2R's; a UMOV of the same UR 1 cycle before is safe (WAW at 1). An arch with
# the opcode but unmeasured laws takes these floors and says so (DIRECT_UR_MEASURED).
DIRECT_UR_INS_KEY = "CS2UR_UR_SR"
DIRECT_UR_MEASURED = ("sm_120a",)
CS2UR_RESULT_FLOOR = 6       # elapsed before a vector reader (MOV R, UR)
CS2UR_UALU_FLOOR = 4         # elapsed before a uniform reader
_DIRECT_UR: dict = {}


def _schema_raw(arch):
    """The bytes of ``arch``'s installed schema, or None."""
    import os
    try:
        from lineinfo_split import _extern
        path = os.path.join(_extern.solver_root(), "schemas", str(arch),
                            "schema.json")
        with open(path, "rb") as f:
            return f.read()
    except (OSError, ImportError, ValueError):
        return None


def schema_ins_keys(arch):
    """The instruction keys of ``arch``'s schema (its ``ins_key_index``, else every variant's
    ``ins_key``); None when not installed. Decodes only the index object, not the 12-30 MB
    file."""
    import json
    raw = _schema_raw(arch)
    if raw is None:
        return None
    # The index is the one occurrence whose value is an object (``_meta`` names the same key
    # over a list): decode candidates until the object shows up.
    key = b'"ins_key_index":'
    dec = json.JSONDecoder()
    at = raw.find(key)
    while at >= 0:
        try:
            obj, _end = dec.raw_decode(
                raw[at + len(key):].decode("utf-8", "replace").lstrip())
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return set(obj)
        at = raw.find(key, at + len(key))
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    idx = doc.get("ins_key_index") if isinstance(doc, dict) else None
    if isinstance(idx, dict):
        return set(idx)
    variants = doc.get("variants") if isinstance(doc, dict) else None
    if not isinstance(variants, dict):
        return None
    return {e["ins_key"] for e in variants.values()
            if isinstance(e, dict) and isinstance(e.get("ins_key"), str)}


def direct_ur_variants(doc) -> list:
    """Keys of the CS2UR variants writing a UR from a source table naming SR_CLOCKLO."""
    out = []
    variants = doc.get("variants") if isinstance(doc, dict) else None
    for key, e in (variants or {}).items():
        if not isinstance(e, dict) or e.get("base_name") != "CS2UR":
            continue
        ops = e.get("operands") or []
        if len(ops) < 2 or not all(isinstance(o, dict) for o in ops[:2]):
            continue
        if ops[0].get("kind") != "UR":
            continue
        table = ops[1].get("value_table") or {}
        if isinstance(table, dict) and "SR_CLOCKLO" in table.values():
            out.append(key)
    return out


def _code_digest(fn) -> str:
    """sha256 of a loaded function's code (bytecode, names, constants, nested code, defaults),
    never its source on disk: a resident process with older code keys what that code computed.
    A set constant is hashed sorted (its repr follows the hash seed)."""
    import hashlib
    import types
    h = hashlib.sha256()

    def const(k) -> str:
        return (repr(sorted(map(const, k))) if isinstance(k, frozenset)
                else repr(tuple(map(const, k))) if isinstance(k, tuple) else repr(k))

    def feed(c):
        h.update(c.co_code)
        h.update(repr((c.co_names, c.co_varnames)).encode())
        for k in c.co_consts:
            if isinstance(k, types.CodeType):
                feed(k)
            else:
                h.update(const(k).encode())
    feed(fn.__code__)
    h.update(const((fn.__defaults__ or (), tuple(sorted((fn.__kwdefaults__ or {}).items()))))
             .encode())
    return h.hexdigest()


def _schema_direct_ur(arch):
    """Does ``arch``'s schema carry the direct capture? None when not installed. Kept on disk by
    the schema's bytes and the deciding code (pristine_cache.schema_fact): a cold CLI decoded the
    whole file for it."""
    import hashlib
    import json
    from . import pristine_cache
    raw = _schema_raw(arch)
    if raw is None:
        return None
    if b"CS2UR" not in raw:
        return False

    def compute():
        try:
            doc = json.loads(raw)
        except ValueError:
            return None
        return bool(direct_ur_variants(doc))
    return pristine_cache.schema_fact("direct_ur", hashlib.sha256(raw).hexdigest(),
                                      _code_digest(direct_ur_variants), compute,
                                      kind=bool)


_UNIFORM_STORE: dict = {}


def uniform_store(arch):
    """Does ``arch``'s schema carry ``USTGR``, the immediate ring's store? None when not
    installed (the edit lane judges then). sm_120a has none. Cached."""
    if arch not in _UNIFORM_STORE:
        raw = _schema_raw(arch) if arch is not None else None
        _UNIFORM_STORE[arch] = None if raw is None else b'"USTGR' in raw
    return _UNIFORM_STORE[arch]


def direct_ur_capture(arch) -> bool:
    """Does ``arch``'s schema carry ``CS2UR URd, SR_CLOCKLO``? Read by content, never from a
    hand list; False for an unknown arch or missing schema. Cached."""
    if arch is None:
        return False
    if arch not in _DIRECT_UR:
        _DIRECT_UR[arch] = bool(_schema_direct_ur(arch))
    return _DIRECT_UR[arch]


# Blackwell UR file: UR0..UR79; UR80+ faults at decode. regflow's _UR_MAX says the
# same, so this is a second guard.
UR_SILICON_MAX = 79
# The arches whose silicon measured the capture primitives.
BLACKWELL = ("sm_100a", "sm_103a", "sm_120a")
# Arches ktime and the SASS trace build for: the fleet from sm_80 (no sm_75 GPU to prove it
# on). CS2R and the pacing class are taken as Blackwell's everywhere; the UR ceiling is
# regflow's per arch; rows use the arch's spelling, and the scheduler of record proves their
# dependencies on the arch's own tables.
KTIME_ARCHES = tuple(a for a in ALL_ARCHS if a != "sm_75")

# Pinned-word floors (sm_100a): back-to-back CS2R is max(stall, 2); a reader needs 4 on
# silicon (we keep the mined 6 the verifier rules on). CS2R's write barrier is a no-op:
# never arm it expecting protection.
CS2R_B2B_STALL = 2       # issue_pair CS2R|CS2R
CS2R_RESULT_FLOOR = 6    # elapsed before any consumer reads the stamp
CS2R_TO_R2UR_FLOOR = 6   # CS2R|R|R2UR

# The pacing class: an inserted CS2R, R2UR or MOV pinned at stall 1 beside an int-ALU
# row (IADD3, LOP3, MOV, SHF, PRMT, ISETP, SEL, FMNMX) or each other is held to 2 by the
# hardware in both directions; beside IMAD, FFMA, DFMA, memory, MUFU, S2R, SHFL, BAR or NOP
# the 1 is honoured. That is the scheduler's dep-free pacing law
# (predict_stall Tables.issue_pacing), so the class is derived from its tables, never listed.
INSERTED_VECTOR_ROOTS = ("CS2R", "R2UR", "MOV")
_PACED_ROOTS: dict = {}


def paced_roots(arch):
    """Roots that pace an inserted CS2R/R2UR/MOV at 2 cycles on ``arch`` (the inserted roots
    always included). None for an unknown arch or unreachable tables: the emitter then counts
    every row as paced. Cached."""
    if arch is None:
        return None
    if arch in _PACED_ROOTS:
        return _PACED_ROOTS[arch]
    out = None
    from .plan import stall_modules  # lazy: plan imports this module
    try:
        mods = stall_modules("predict_stall", "api", "stall_laws")
        ps, api = mods["predict_stall"], mods["api"]
        tbl = ps.Tables(api.ArtifactBundle().tables, arch)
    except (OSError, ValueError, LookupError, RuntimeError):
        # no checkout (KtimeUnavailable), a missing, partial or corrupt bundle (ArtifactError), an
        # arch without tables; a renamed name or a changed signature raises
        tbl = None
    if tbl is not None:
        cands = set(INSERTED_VECTOR_ROOTS)
        for key in tbl.issue_pair:
            cands.update(key.split("|"))
        for name in ("INT_HALF", "INT_HALF_90", "INT_CORE_120", "ALU_CLASS",
                     "FMA_CLASS", "VEC_ALU", "DP2_PROD", "DP2_CONS"):
            cands.update(getattr(mods["stall_laws"], name, ()))
        roots = set(INSERTED_VECTOR_ROOTS)
        for r in cands:
            for a in INSERTED_VECTOR_ROOTS:
                if (tbl.issue_pacing(a, r) or 0) >= 2 or \
                        (tbl.issue_pacing(r, a) or 0) >= 2:
                    roots.add(r)
                    break
        out = frozenset(roots)
    _PACED_ROOTS[arch] = out
    return out


# Pinned stalls of inserted uniform rows (the epilogue's, the loop clock's counter): the scheduler's
# own answer for each opcode pair on sm_100a (fixed latency, so kernel-independent).
# apply-project keeps pins as they are, so a pin below the floor would read a stale value.
UALU_RAW_STALL = 4          # uniform op -> a uniform op reading its result
UALU_TAIL_STALL = 2         # a uniform op whose result nothing reads next
# A 64-bit uniform pair (a UIMAD.WIDE, or a ULOP3 rewriting its low half) -> the next uniform op on
# the pair. nvidia_mimicry's floors (kbox sass analyze of the global ring's
# entry): ULOP3 -> UIMAD.WIDE 9 on sm_90a, 6 on sm_103a, 5 on sm_120a;
# UIMAD.WIDE -> ULOP3 6 on sm_90a. One value covers them all.
UALU_WIDE_STALL = 9
# ISETP -> a vector row guarded by its predicate (the scheduler's answer, sm_100a).
VPRED_RAW_STALL = 13

# R2UR -> the first uniform reader of the UR. The scheduler says 13; silicon on sm_100a reads
# the old value at stall 1..7 and the new from 8. Unmeasured arches keep 13.
UR_MOVE_TO_UALU_STALL = 13
# sm_120a: the same 8.
UR_MOVE_TO_UALU_MEASURED = {"sm_100a": 8, "sm_120a": 8}


def ur_move_to_ualu_stall(arch) -> int:
    """The pinned stall of an R2UR whose UR a uniform op reads next (13 when unmeasured)."""
    return UR_MOVE_TO_UALU_MEASURED.get(arch, UR_MOVE_TO_UALU_STALL)


# The deferred barrier (sm_120a, B300 sgemm too): BAR.SYNC.DEFER_BLOCKING (__syncthreads)
# does not hold a warp at the BAR. It keeps issuing register-only rows and is held at its
# first other row (memory, S2R, UMOV, VOTEU, SHFL, MUFU, DEPBAR, NOP, branches, another BAR)
# until release. A CS2R right behind reads the warp's arrival: one bar bracket read 2 cycles
# where early warps waited 584k. Only a row at least the BAR's issue floor behind is held,
# so a deferred barrier's post stamp sits behind a NOP at that floor.
BAR_RELEASE_ROW = "NOP"
# The NOP's distance behind the BAR without a scheduler table (6 on sm_90a..sm_120a, 8
# between two BARs; the larger for an unknown arch).
BAR_RELEASE_FLOOR = 8
_BAR_RELEASE_FLOORS: dict = {}

# A WARPGROUP.DEPBAR keeps 2 in front of the next row: ptxas never writes less (0 of 2,221
# sm_90a rows), but the scheduler's tables accept 1, which would let a stamp right after
# take the second cycle. Kept here until the producer is fixed.
WGMMA_DEPBAR_FLOOR = 2


def user_stall_floor(text: str, arch=None, next_text=None) -> int:
    """The least stall ktime may leave on user row ``text`` when ``next_text`` of ours
    follows: WGMMA_DEPBAR_FLOOR on a WARPGROUP.DEPBAR, the DEPBAR.LE issue floor, else 1."""
    body = text.strip()
    if body.startswith("@"):
        body = body.split(None, 1)[1] if " " in body else ""
    op = body.split(None, 1)[0] if body else ""
    if op.startswith("WARPGROUP.DEPBAR"):
        return WGMMA_DEPBAR_FLOOR
    if op.startswith("DEPBAR"):
        return max(1, depbar_le_floor(body, arch, next_text))
    return 1


_DEPBAR_FLOORS: dict = {}


def depbar_floors(arch):
    """``(IssueFloors, s10_depbar)`` for a DEPBAR.LE on ``arch`` (verify_barriers S10), or
    None when nothing is floored or no checkout is reachable. Cached."""
    if arch is None:
        return None
    if arch not in _DEPBAR_FLOORS:
        out = None
        from .plan import KtimeUnavailable, stall_modules  # lazy: plan imports this module
        try:
            mods = stall_modules("silicon_rules", "barrier_rules")
            floors = mods["silicon_rules"].issue_floors(arch, "DEPBAR")
            if floors.max:
                out = (floors, mods["barrier_rules"].s10_depbar)
        except KtimeUnavailable:  # no checkout; a name it lacks raises
            pass
        _DEPBAR_FLOORS[arch] = out
    return _DEPBAR_FLOORS[arch]


def depbar_le_floor(text: str, arch, next_text=None) -> int:
    """The DEPBAR.LE issue floor (S10): the cycles our row must issue behind
    ``DEPBAR.LE SBn, k`` on ``arch`` (sm_120a: 4 for all but a NOP; sm_103a: LDS/LDSM 4).
    ``next_text`` None takes the largest floor; the ``default`` binds even behind an exempt
    first row, since our later rows need it. 0 elsewhere or without a checkout."""
    got = depbar_floors(arch)
    if got is None:
        return 0
    floors, is_depbar = got
    if not is_depbar(text):
        return 0
    if next_text is None:
        return floors.max
    nxt = next_text.strip()
    if nxt.startswith("@"):
        nxt = nxt.split(None, 1)[1] if " " in nxt else ""
    root = nxt.split(None, 1)[0].split(".", 1)[0] if nxt else ""
    return max(floors.default, floors.floor_for(root))


def plain_bar_release_keep(text: str, arch, stall: int) -> int:
    """The stall an unguarded plain ``BAR.SYNC`` with original stall ``stall`` keeps in
    front of the next row when ktime's hold model frees the earlier stores' sources there,
    else 0. The verifier's ``bar_sync_completes_sts`` decides, on its measured arches and
    gap; the gap it returns is what every later row must stay behind the barrier, so a stamp
    hidden in the barrier's stall never lands inside it. 0 with no checkout (the hold model
    cannot run then either)."""
    body = text.strip()
    if not body or body.startswith("@") or arch is None:
        return 0
    if body.split(None, 1)[0] != "BAR.SYNC":
        return 0
    from .plan import KtimeUnavailable, stall_modules  # lazy: plan imports this module
    try:
        vb = stall_modules("verify_barriers")["verify_barriers"]
    except KtimeUnavailable:
        return 0
    canon = vb.arch_rule_sets(arch)[0]
    if not vb.bar_sync_completes_sts(canon, int(stall)):
        return 0
    return int(vb.BAR_SYNC_STS_READ_GAP)


def defers_barrier(text: str) -> bool:
    """Is ``text`` a BAR that defers its blocking point (``.DEFER_BLOCKING``)?"""
    body = text.strip()
    if body.startswith("@"):
        body = body.split(None, 1)[1] if " " in body else ""
    op = body.split(None, 1)[0] if body else ""
    return op.startswith("BAR.") and ".DEFER_BLOCKING" in op


# ULDC (LDCU's spelling before Blackwell) is fixed latency and may not arm a barrier (S3).
# Its pinned stall before a reader: the scheduler's ULDC -> UMOV answer, 12 on sm_75/80/89
# and 6 on sm_90a, the larger kept everywhere.
ULDC_FIXED_STALL = 12

_RULE_SETS: dict = {}


def _rule_sets(arch):
    """``(vl_w, s3_roots)`` of the verifier for ``arch``: roots that must arm a write barrier
    and fixed-latency roots that may not. None without a checkout. Cached."""
    if arch not in _RULE_SETS:
        out = None
        from .plan import KtimeUnavailable, stall_modules  # lazy: plan imports this module
        try:
            vb = stall_modules("verify_barriers")["verify_barriers"]
            _canon, vl_w, s3_roots, _s4, _na = vb.arch_rule_sets(arch)
            out = (frozenset(vl_w), frozenset(s3_roots))
        except KtimeUnavailable:  # no checkout
            pass
        _RULE_SETS[arch] = out
    return _RULE_SETS[arch]


def scoreboarded(root: str, arch) -> bool:
    """Must a ``root`` row arm a write barrier on ``arch``? R2UR does on sm_75/80/89 only.
    Unknown arch or no checkout: False, and the verifier refuses a missing barrier."""
    rs = _rule_sets(arch)
    return bool(rs) and root in rs[0]


def stg_store(arch) -> bool:
    """THE STG STORE: does an immediate ring on ``arch`` store each firing with
    STG? It does where the schema is installed and has no USTGR (``uniform_store``). Whether
    the ring can run there at all is ``ring_courier``."""
    return uniform_store(arch) is False


#: How THE STG STORE's reasons begin: its scoreboard's (loopmodes._stg_ring_choice) and its
#: registers' (regplan._seat_stg_store). A point with one stays in loop mode 'last'.
STG_SHORT = "its ring's STG store needs"

#: How THE BORROWED RING's reasons begin (regplan._try_stamps, regplan.ur_lend_short): the
#: firing found no uniform registers dead at its own rows. A point with one stays in loop mode
#: 'last'.
LEND_SHORT = "its ring's firing needs"


def ring_courier(arch) -> bool:
    """Can an immediate ring capture on ``arch``? Its stamp goes through a courier R2UR, which
    must read its source at issue: on sm_75, sm_80 and sm_89 it reads it late (``scoreboarded``),
    and the stamp it carried could be a later one. False too where the verifier's rules are not
    installed, so that nothing is assumed of an arch they cannot answer for."""
    return bool(_rule_sets(arch)) and not scoreboarded("R2UR", arch)


def fixed_latency(root: str, arch) -> bool:
    """Is ``root`` fixed latency on ``arch`` (S3)? Unknown arch or no checkout: False."""
    rs = _rule_sets(arch)
    return bool(rs) and root in rs[1]


def bar_release_floor(arch) -> int:
    """The cycles a NOP behind a deferred BAR waits so the barrier holds it: the scheduler's
    NOP-behind-BAR floor, else BAR_RELEASE_FLOOR. Cached."""
    if arch in _BAR_RELEASE_FLOORS:
        return _BAR_RELEASE_FLOORS[arch]
    out = BAR_RELEASE_FLOOR
    if arch is not None:
        from .plan import KtimeUnavailable, stall_modules  # lazy: plan imports this module
        try:
            t = stall_modules("silicon_rules")["silicon_rules"].issue_floors(
                arch, "BAR")
            if t.default:
                out = int(t.floors.get(BAR_RELEASE_ROW, t.default))
        except KtimeUnavailable:  # no checkout
            pass
    _BAR_RELEASE_FLOORS[arch] = out
    return out


@dataclass(frozen=True)
class WarpFilter:
    """Which warps the document keeps, and its early and late groups. Fields AND
    together; an empty filter is every warp, no groups.

    ``ctas``: an inclusive range of linear block ids, a warp's slot its index inside it.
    ``smids``: an inclusive SM id range (SR_VIRTUALSMID). ``warp_in_cta``: one warp index per
    selected CTA, one compact slot per CTA (it samples CTA progress; it does not claim to be
    the CTA's last warp).

    ``early`` / ``late``: the first M and last N units (warps or CTAs) to start
    (``by="entry"``) or finish (``by="exit"``), per SM with ``smids``. Captured mode: every
    warp stores and the host picks the groups.

    ``max_warps``: counted mode, slots from an atomic at the exit block, so the first
    ``max_warps`` to finish store. With ``late`` the buffer also holds a ring of
    ``ring_slots`` by finish order (the ring law), so the last to finish remain. The driver
    switches to counted mode itself when captured mode would not fit the readback budget.

    ``tail_ctas``: a second block range after ``ctas`` in the same buffer, the fallback for an
    over-budget ``by: entry`` request (head and tail CTAs by launch order)."""
    ctas: Optional[tuple] = None
    smids: Optional[tuple] = None
    max_warps: Optional[int] = None
    early: Optional[int] = None
    late: Optional[int] = None
    unit: str = "warp"
    by: str = "entry"
    tail_ctas: Optional[tuple] = None
    warp_in_cta: Optional[int] = None
    # Direct capture: up to MAX_RANGES sorted, disjoint, inclusive ranges of global warp
    # indices or linear CTA ids, their slots in range order.
    warp_ranges: Optional[tuple] = None
    cta_ranges: Optional[tuple] = None

    def __bool__(self) -> bool:
        return (self.ctas is not None or self.smids is not None
                or self.max_warps is not None or self.early is not None
                or self.late is not None or self.tail_ctas is not None
                or self.warp_in_cta is not None or self.ranges)

    @property
    def ranges(self) -> bool:
        return self.warp_ranges is not None or self.cta_ranges is not None

    def segments(self, wpb: int) -> Optional[list]:
        """``[(first global warp, warps)]`` of ``ctas`` or the ranges in slot order, else None."""
        if self.warp_ranges is not None:
            return [(int(lo), int(hi) - int(lo) + 1) for lo, hi in self.warp_ranges]
        if self.cta_ranges is not None:
            return [(int(lo) * wpb, (int(hi) - int(lo) + 1) * wpb)
                    for lo, hi in self.cta_ranges]
        if self.ctas is not None and self.tail_ctas is None \
                and self.warp_in_cta is None and not self.counted:
            lo, hi = self.ctas
            return [(int(lo) * wpb, (int(hi) - int(lo) + 1) * wpb)]
        return None

    def dual_segments(self, wpb: int) -> Optional[list]:
        """The segments a dual copy times: ``segments``, but None when an SM filter also
        narrows the warps, which a dual copy's layout cannot (runner.check_dual_build)."""
        return None if self.smids is not None else self.segments(wpb)

    @property
    def counted(self) -> bool:
        """True when an atomic counter hands out the slots."""
        return self.max_warps is not None

    @property
    def ring_slots(self) -> int:
        """The counted mode's late ring: the next power of two >= 4 * ``late``; 0 without."""
        if not self.counted or not self.late:
            return 0
        return 1 << max(0, (4 * int(self.late) - 1).bit_length())

    @property
    def slots_per_domain(self) -> int:
        """Counted mode: the slots one counter hands out (cap plus ring)."""
        return int(self.max_warps or 0) + self.ring_slots

    def ring_slot(self, c: int) -> int:
        """The ring law: counter value ``c``'s own slot below the cap, a ring slot after."""
        cap = int(self.max_warps or 0)
        if c < cap or not self.ring_slots:
            return c
        return cap + ((c - cap) & (self.ring_slots - 1))

    @property
    def per_sm(self) -> bool:
        """True when the counter (or the group order) is per SM."""
        return self.smids is not None

    @property
    def groups(self) -> bool:
        """True when the filter names an early or a late group."""
        return self.early is not None or self.late is not None

    def request(self) -> dict:
        """The filter as a request writes it (replayable); ``unit`` and ``by`` only beside a
        group, where they mean something."""
        out = {}
        if self.warp_in_cta is not None:
            out["warp_in_cta"] = self.warp_in_cta
        if self.ctas is not None:
            out["ctas"] = [int(self.ctas[0]), int(self.ctas[1])]
        if self.smids is not None:
            out["smids"] = [int(self.smids[0]), int(self.smids[1])]
        if self.max_warps is not None:
            out["max_warps"] = int(self.max_warps)
        if self.early is not None:
            out["early"] = int(self.early)
        if self.late is not None:
            out["late"] = int(self.late)
        if self.tail_ctas is not None:
            out["tail_ctas"] = [int(self.tail_ctas[0]), int(self.tail_ctas[1])]
        for key in ("warp_ranges", "cta_ranges"):
            if getattr(self, key) is not None:
                out[key] = [[int(lo), int(hi)] for lo, hi in getattr(self, key)]
        if self.groups:
            out["unit"] = self.unit
            out["by"] = self.by
        return out


# What a refusal from one of ktime's own internal checks tells its reader: the step they
# can take, since the check names itself in words a user cannot act on.
SELF_FAULT_REPORT = ("report it with the cubin and the request (keep_work / --keep-work keeps "
                     "ktime's work files, the shard cubins among them).")
SELF_FAULT_TAIL = " This is a fault in ktime, not in your kernel: " + SELF_FAULT_REPORT
# Where ktime's own checks put their markers; never in quoted user input.
_SELF_FAULT = re.compile(
    r"\b(?:planner|emitter|driver)(?: call order)? bug\b[^()]*\)$|"
    r"\(planner/emitter disagree\)$|should have refused it\)$|^planner bug\b")


def self_fault_words(message: str) -> str:
    """``message`` plus SELF_FAULT_TAIL when it reports a failed internal check and does not
    say so already. A multi-line message is a tool's output and is left alone."""
    message = str(message)
    if "\n" not in message and _SELF_FAULT.search(message.rstrip(" .")) \
            and "fault in ktime" not in message:
        message = message.rstrip() + ("" if message.rstrip().endswith(".") else ".") \
            + SELF_FAULT_TAIL
    return message


class KtimeError(Exception):
    """Named refusal. code is one of REFUSALS; message names the fix."""

    def __init__(self, code: str, message: str, detail: dict | None = None):
        assert code in REFUSALS, code
        super().__init__(self_fault_words(message))
        self.code = code
        self.detail = detail or {}


@dataclass
class Producer:
    """Static attribution: a row that SET the scoreboard a point waits on."""
    row: int
    pc: str
    text: str
    barrier: int
    line: Optional[int] = None
    lat_class: Optional[str] = None
    # True only for an unconditional producer that dominates the wait and arms its write
    # scoreboard; None for older or unclassified attribution.
    write_completion: Optional[bool] = None


@dataclass
class Point:
    """One instrumentation site, before register planning."""
    pid: int                      # stable id (rank order)
    kind: str                     # POINT_KINDS
    row: int                      # anchor row index (non-label idx)
    pc: str                       # "0x.." origin selector
    shape: str = SHAPE_SINGLE
    wait_bits: tuple[int, ...] = ()
    producers: list[Producer] = field(default_factory=list)
    classes: tuple[str, ...] = ()       # POINT_CLASSES; () for entry/exit
    loop_header: Optional[int] = None   # inside this natural loop, if any
    lane_varying: bool = False          # not on the warp-uniform spine
    dominates_exit: bool = True         # False -> needs sentinel init
    rank: float = 0.0
    anchor: bool = False                # rides in EVERY shard
    forced: bool = False                # named by the caller: ranks first, never dropped
    pinned: bool = False                # an anchor named by row: beats ranked anchors
    # mbar_wait / bar: the spin loop's [head, back edge]; sass_block: the block's rows.
    span: Optional[tuple[int, int]] = None
    # mbar_wait with a peeled first try and retry loop: the post stamp goes after each of these
    # rows; one home, two sites, one fires per pass.
    post_rows: tuple[int, ...] = ()
    note: Optional[str] = None
    # Per-shard notes (dropped producer stamps, chain wiring, the emitter's own
    # choices). Shards differ, so the driver keeps the measuring shard's
    # (driver._settle_shard_facts).
    prod_drop_notes: tuple = ()
    chain_notes: tuple = ()
    shard_notes: tuple = ()
    # The row the producer stamp follows (the last dominating row arming a waited bit);
    # ``producer_evidence``: it is in another block, evidence rather than proof.
    producer_row: Optional[int] = None
    producer_evidence: bool = False
    # The requested latency mode asks for this wait's producer stamp (its producer's
    # class passed the filter), and why it has none when it has none (plan latency.points).
    producer_asked: bool = False
    producer_why: Optional[str] = None
    # A stamp of this point (its own, a span's post or the producer stamp) sits in rows that part
    # of the warp may skip, so a copy kept in an R is right only in the lanes that ran it.
    partial_stamp: bool = False
    # The row the ring's producer sample follows: ``producer_row`` when the producer is in
    # the wait's loop, else a loop-carried arm after the wait, which the ring pairs with the
    # wait's next firing (report.decode_smem_ring).
    producer_ring_row: Optional[int] = None
    # Set by driver._ring_points: the producer sample's row when capturable, else None with
    # the reason in ``ring_prod_why``.
    ring_prod_row: Optional[int] = None
    ring_prod_why: Optional[str] = None
    # Set by driver._ring_points: why a bracket the ring took keeps its arrival stamp only (a
    # row rule), so the ring's warnings can name it; None while it keeps its bracket.
    ring_arrival_why: Optional[str] = None
    # sass_block: {"block", "label", "lines", "first_pc", "last_pc", "rows"}.
    sass_block: Optional[dict] = None
    # The user's name for a mark or bracket point (``points[].label``).
    label: Optional[str] = None
    # Names of the marks whose instant is this point's first stamp; a point a mark lands
    # on becomes pinned.
    marks: tuple = ()
    # {"names", "first_pc", "last_pc", "rows"} for a point timing one or more brackets.
    bracket: Optional[dict] = None
    # Shared arrival: a span whose first row holds a wait point reuses that wait's pre
    # stamp (one clock read, the shared capture). True on both when the stamps are one slot;
    # a span whose first row is a branch target keeps its own stamp.
    shares_arrival: bool = False
    # A point kept only because a mark names its stamp: the headline never leads with one.
    mark_host: bool = False
    # Set by driver._settle_shard_facts from the measuring shard: why this wait point
    # kept one stamp (a WAIT_LOST_CAUSES key), and whether that stamp sits "before" or "after"
    # its row (None when the emitter kept no record). None: both stamps, or not a wait.
    wait_lost: Optional[str] = None
    wait_stamp: Optional[str] = None
    # Set with them, for a wait that kept one stamp only: the measuring shard holds its
    # producer stamp, which times the producer as well, so a total can end at the
    # one stamp it kept. False for a wait that kept both, with or without a producer stamp.
    wait_producer: bool = False
    # Set by points.py: a wait row the person wrote, where a NOP right after the label a
    # branch lands on takes the landing (points._mark_nop_fix says which rows qualify).
    nop_fix: bool = False
    # The sentence naming the pattern and producer through which points.opcodes
    # selected this wait (points.selected_by_text); None when no pattern matched it.
    selected_by: Optional[str] = None


@dataclass
class Home:
    """Where one stamp lives until exit. ``regs`` is the staging chain (("R37",), or
    ("R37", "UR12") via R2UR); the final location is regs[-1]. ``slots``: its clock word."""
    storage: str                        # STORAGE_R | STORAGE_UR
    regs: tuple[str, ...]               # ("R37",) or ("R37", "UR12")
    r2ur_row: Optional[int] = None      # where the R->UR move is placed
    init: Optional[str] = None          # None | "sentinel" | "ladder"
    # Sentinel homes: the zero init goes before this row, the latest running before every
    # EXIT the capture misses.
    init_row: Optional[int] = None
    # Zero ladder: the EXIT rows whose site branches to the block through the zeroing ladder.
    ladder: tuple[int, ...] = ()
    slots: tuple[int, ...] = ()
    # The R2UR follows the CS2R at once; the CS2R then keeps stall >= 6 so the move reads a
    # settled stamp. Costs cycles, needs no long-lived R.
    courier_immediate: bool = False
    # A multi-site home (Point.post_rows): every anchor row; a courier is immediate at each.
    sites: tuple[int, ...] = ()
    # THE BORROWED RING: a ring point's courier UR that is only dead at the firing's own
    # rows, written by the R2UR and read by the store a few rows on. It holds nothing at EXIT:
    # no zero, no clock word and no exit store. The point's last firing is the ring's newest
    # entry (merge._borrowed_last).
    borrowed: bool = False
    # The point's direct-capture plan, shared by its pre and post homes.
    store: Optional[dict] = None

    def regs_final(self) -> tuple[str, ...]:
        """The register the exit block stores from; none for a stamp stored at capture,
        and for a borrowed ring's."""
        if self.storage == STORAGE_STORE or self.borrowed:
            return ()
        return (self.regs[-1],) if self.regs else ()

    @property
    def direct(self) -> bool:
        """A UR home written by CS2UR itself: no courier R, no R2UR."""
        return (self.storage == STORAGE_UR and len(self.regs) == 1
                and self.regs[0].startswith("UR"))

    @property
    def courier(self) -> bool:
        """A UR home reached through an R and an R2UR move."""
        return self.storage == STORAGE_UR and len(self.regs) > 1


@dataclass
class PlannedPoint:
    point: Point
    home_pre: Optional[Home] = None     # bracket/waitmove: the pre stamp
    home: Home = None                   # the (post) stamp
    perturbation: str = "free"          # "free" | "+N cy"
    shard: int = 0
    # Pair shapes: the constant non-wait cycles inside (post - pre), from the pinned stalls.
    wait_const: Optional[int] = None
    # This wait's pre stamp is the previous wait's stamp (``home_pre`` is its ``home``).
    chain_pre: Optional["PlannedPoint"] = None
    # The chain note this shard wrote.
    chain_note: Optional[str] = None
    # The shape this shard emits (``shape_of``); None: the Point's. Kept per shard because the
    # Point is shared, and one shard's change once reached another's emitter.
    shape: Optional[str] = None
    # The notes this shard's emitter wrote on the point, in order.
    shard_notes: tuple = ()
    # "immediate": every firing goes to a ring in the buffer.
    ring: Optional["RingPlan"] = None
    # THE STG STORE: ``(even R pair, (R a stamp word))`` of a ring point on an arch
    # with no USTGR, dead across the firing's store rows by the home planner's liveness.
    store_regs: Optional[tuple] = None
    # THE BORROWED RING: the even UR pair a ring point's firing computes its address in,
    # dead across the firing's rows by the home planner's liveness; None: the ring's own pair.
    store_urs: Optional[int] = None
    # {"tag", "word", "words"}: this point's samples in its smem ring batch.
    smem_ring: Optional[dict] = None
    # The producer stamp's home. ``prod_shared``: it is another stamp's on the same slot.
    # ``total_const``: total = (post - prod) - total_const; None = not measurable.
    home_prod: Optional[Home] = None
    prod_shared: bool = False
    total_const: Optional[int] = None
    # Why direct capture held no producer stamp for this wait (direct._plan_producer).
    prod_why: Optional[str] = None
    # The shared capture: this stamp rides another point's CS2R at the same slot (one register
    # or ring word; ``point_homes`` counts it once).
    pre_shared: bool = False
    stamp_shared: bool = False
    # "before" or "after" the mark's row, where the emitter put the stamp it names.
    mark_stamp: Optional[str] = None
    # why this shard keeps one stamp of a wait pair (a WAIT_LOST_CAUSES key), and
    # where the emitter put that stamp ("before" or "after" the row).
    wait_lost: Optional[str] = None
    wait_stamp: Optional[str] = None


def shape_of(pp: "PlannedPoint") -> str:
    """The shape ``pp``'s shard emits: its own, else the point's."""
    return pp.shape if pp.shape is not None else pp.point.shape


def set_shape(pp: "PlannedPoint", shape: str) -> None:
    """The emitter's shape change for this shard. The Point takes it too, for an emitter on
    its own; the build sets every shard's shape first and the Point's from the measuring
    shard after (driver._settle_shard_facts)."""
    pp.shape = shape
    pp.point.shape = shape


# A point's note: clauses joined by "; ", always through add_note (plain concatenation ran
# notes together and left leading spaces).
NOTE_SEP = "; "


def _clause(text) -> str:
    """One clause: no leading separator, no surrounding space."""
    c = str(text or "").strip()
    while c.startswith(";"):
        c = c[1:].strip()
    return c


@functools.lru_cache(maxsize=1024)
def _clause_re(clause: str):
    """A whole clause of a note, so "no room" is not found inside "no room at #4". Kept per
    clause: a plan asks for the same few clauses thousands of times."""
    return re.compile(r"(?:^|;\s*)" + re.escape(clause) + r"(?=\s*;|\s*$)")


def add_note(note: Optional[str], clause: str) -> Optional[str]:
    """``note`` with ``clause`` added once, after a "; " (none before the first)."""
    c = _clause(clause)
    n = _clause(note)
    if not c:
        return n or None
    if not n:
        return c
    if _clause_re(c).search(n):
        return n
    return n.rstrip(";").rstrip() + NOTE_SEP + c


def drop_note(note: Optional[str], clause: str) -> Optional[str]:
    """``note`` without the clause ``clause`` (and its separator)."""
    c = _clause(clause)
    if not note or not c:
        return note
    return _clause(_clause_re(c).sub("", note)) or None


def drop_note_re(note: Optional[str], rx) -> Optional[str]:
    """``note`` without every clause ``rx`` matches at a clause's start."""
    if not note:
        return note
    at_clause = re.compile(r"(?:^|;\s*)(?:" + rx.pattern + ")", rx.flags)
    return _clause(at_clause.sub("", note)) or None


# A row in words: notes name rows as the SASS pane's # column does ("#52", 1-based) so a
# reader finds them; data fields (``row``, ``span``) stay 0-based. ``parse_provenance``
# reads "#52" back as row 51 and still reads a stored capture's "row 51".
def row_ref(row) -> str:
    """Row ``row`` (0-based) as the SASS pane's # column shows it."""
    return f"#{int(row) + 1}"


def rows_ref(first, last) -> str:
    """Rows ``first``..``last`` (0-based, inclusive): "#52–#55"."""
    if int(first) == int(last):
        return row_ref(first)
    return f"{row_ref(first)}–{row_ref(last)}"


def rows_list(rows) -> str:
    """Several rows: "#26, #31"."""
    return ", ".join(row_ref(r) for r in rows)


def record_shard_note(pp: "PlannedPoint", note: str) -> None:
    """A note the emitter writes about its own shard's choices: kept on the PlannedPoint in
    order, recorded on the Point and put on its note once (an anchor rides every shard).
    driver._settle_shard_facts keeps the measuring shard's."""
    note = _clause(note)
    if note not in pp.shard_notes:
        pp.shard_notes = pp.shard_notes + (note,)
    pt = pp.point
    written = tuple(getattr(pt, "shard_notes", ()) or ())
    if note not in written:
        pt.shard_notes = written + (note,)
    pt.note = add_note(pt.note, note)


def record_chain_note(pp: "PlannedPoint", note: str) -> None:
    """One shard's chain note (a later one of the same shard replaces it), recorded on the
    shared Point and put on its note once; the driver keeps the measuring shard's."""
    note = _clause(note)
    pp.chain_note = note
    pt = pp.point
    written = tuple(getattr(pt, "chain_notes", ()) or ())
    if note not in written:
        pt.chain_notes = written + (note,)
    pt.note = add_note(pt.note, note)


@dataclass
class RingPlan:
    """Where every firing of one immediate loop point is stored: the last ``entries``
    firings, with a counter word that orders them. ``start``/``count`` are clock words.
    Layout ``single``: one word per firing; ``pre-post``: two, the pre stamp at
    ``2 * (iter & (entries - 1))`` and the post right after."""
    layout: str            # "single" | "pre-post"
    start: int             # clock word of ring entry 0
    count: int             # clock word of the iteration counter
    sb: int                # the scoreboard every ring store arms
    ur_base: int           # even UR pair: this ring's own base address
    ur_iter: int           # UR holding the iteration counter
    ur_addr: int           # even UR pair: this firing's store address
    ur_mask: int           # scratch UR: iter & (entries - 1); ur_addr in THE MASK IN THE ADDRESS
    entries: int = RING_ENTRIES
    # True: ``sb`` is the kernel's own index, waited on by a loop row between our store and the
    # courier's next write, which drains the ring store too, so the capture waits on nothing.
    # False: the ring owns ``sb`` and the capture waits on it.
    shared: bool = False
    # The nearest such user wait row (shared rings), for the note.
    wait_row: Optional[int] = None
    # The capture (or a pair's post block) sits behind the anchor as after-ops: a before-insert
    # at the next row would be skipped by the branch landing there.
    after: bool = False
    # THE STG STORE, on an arch whose schema has no USTGR: the even R pair the
    # firing copies its address into and the R each stamp word is copied into, all dead across
    # the firing's store rows (PlannedPoint.store_regs). None and (): the USTGR store.
    r_addr: Optional[int] = None
    r_data: tuple = ()
    # THE BORROWED RING: ``ur_base`` is the warp's slot base, one pair shared by every
    # borrowed ring of the shard, and ``ur_addr`` (its mask in the low half) is only dead at the
    # firing's rows (PlannedPoint.store_urs). The firing adds the ring's own place in the record,
    # and ends with a NOP that waits for its stores, so no capture waits (``capture_wait``).
    borrowed: bool = False

    @property
    def stg(self) -> bool:
        return self.r_addr is not None

    @property
    def capture_wait(self) -> int:
        """The capture's wait mask: the ring's own index, or nothing when the kernel's covers it
        or when the firing's own closing wait drained the store (THE STG STORE, THE BORROWED
        RING)."""
        return 0 if self.shared or self.stg or self.borrowed else 1 << self.sb

    @property
    def words_per_entry(self) -> int:
        return 2 if self.layout == "pre-post" else 1

    @property
    def words(self) -> int:
        """Ring words, counter word excluded."""
        return self.entries * self.words_per_entry


@dataclass
class RingBatch:
    """One basic block's ring points: word 0 is the tag, then a word per single and two
    per bracket, in row order. ``regs``: batch registers by word (``regs[0]`` the tag)."""
    tag: int
    block: int
    first_row: int
    last_row: int
    pids: tuple
    words: int                      # tag included
    # {"pid", "word", "role"} in capture order; role pre/post/stamp/prod, or wait (a packed
    # bracket's word 0). Two samples may name one word (a shared word: back-to-back captures
    # take one CS2R; the first listed is emitted).
    samples: list = field(default_factory=list)
    regs: tuple = ()
    # The capture emitted last sits after ``last_row``, so the STS tail goes before
    # ``last_row + 1`` and the emitter places it in phase 1. None: read off the samples.
    tail_after: Optional[bool] = None
    # Batch-local registers only: the index this batch's STS tail arms and drains in one
    # unpredicated group, so no ring event outlives the tail. None: the plan's ``sb``.
    sb: Optional[int] = None
    # THE PACKED BRACKET: one bracket in two words, [tag | wait << 8, post], its samples
    # role "wait" at word 0 and "post" at word 1. The pre stamp waits in regs[0], and the tail
    # folds post - pre and the tag into that register before the store.
    packed: bool = False
    # Optional dead 3rd scratch GPR for packed bracket fold (avoids WAW on R_pre).
    fold_tmp: Optional[int] = None

    def capture_after_last_row(self, branch_targets) -> bool:
        """Does the batch's last capture sit after ``last_row``, so its tail goes in before
        ``last_row + 1``? The builder's verdict, else read off the last sample's role and row.
        The emitter places the tail by it, and the drain's planner reads the tail's row
        by it. (``driver/smemring._ring_barrier_conflicts`` still keeps an older copy without
        the producer role.)"""
        if self.tail_after is not None:
            return bool(self.tail_after)
        last_role = self.samples[-1]["role"] if self.samples else "stamp"
        return last_role in ("post", "prod") or self.last_row in branch_targets


@dataclass
class SmemRingPlan:
    """One shard's shared-memory ring. ``start``/``count`` are clock words; the ring's
    ``bytes / 4`` words sit from ``start``, the count word after them."""
    bytes: int
    batch_words: int                # Bmax: 2, 4 or 8
    sb: int                         # the scoreboard every STS arms
    ur_p: int                       # bytes written (never wrapped)
    ur_base: int                    # this warp's ring base
    ur_a: int                       # this batch's address
    ur_w: int                       # setup scratch: the warp index
    ur_t: int                       # ring0 setup, then sticky suffix base
    r_setup: int                    # setup scratch: the S2R target
    regs: tuple                     # all batch registers reserved in this shard
    ring0: int
    shmem: int                      # the caller's dynamic bytes
    shmem_ring: int                 # the ring launch's dynamic bytes
    static_bytes: int
    alloc: int
    batches: list = field(default_factory=list)
    start: int = -1
    count: int = -1
    # None when no user row touches ``sb``; else what shares it (``drain_rows`` hands the
    # index back before kernel use; older captures carry static usage counts).
    sb_shared: Optional[dict] = None
    # The head bumps the byte count before computing the address, so the waiting ULOP3
    # never directly follows a user row arming ``sb`` (S7).
    bump_first: bool = False
    # Exit copy: "lanes" (every active lane copies a chunk), "single" (the elected lane),
    # "control" (both, the elected lane into shadow words the reader compares).
    copy_mode: str = "lanes"
    # The shadow copy's first word (control mode), else -1.
    shadow_start: int = -1
    # The plan sized the ring itself (batches x Bmax x 4 B x trip estimate).
    auto: bool = False
    auto_note: str = ""
    # The launch block (x, y, z): the entry rows derive the warp index from it.
    block_dims: tuple = ()
    # Initial slots kept forever; the rest form the ring (0: the original circular layout).
    prefix_slots: int = 0
    # When persistent GPRs do not fit, each batch borrows dead registers through its store,
    # and its tail drains the read barrier before any user row can overwrite them.
    local_regs: bool = False
    # With one recorded warp per CTA, its ring is ``ring0`` and the other warps share
    # one dummy ring after it (``ring_rings``); None = one ring per warp.
    select_warp: Optional[int] = None
    # The rings one CTA lays out; 0 = one per warp (older plans).
    rings: int = 0
    # THE PACKED BRACKET: word 0's tag bits when a batch packs a wait above the tag
    # (RING_TAG_BITS); 0 = the whole word is the tag (no packed batch, and every older capture).
    tag_bits: int = 0
    # THE RING DRAIN: a driver.ringdrain.RingDrainPlan when the ring is copied to global
    # memory while the kernel runs; None = the ring copies out at EXIT only. Typed
    # loosely because driver imports this module.
    drain: Any = None
    # THE CLUSTER RANK: the kernel has a cluster attribute (1x1x1 included), so the
    # entry setup puts its CTA's rank (SR_CgaCtaId << 24) into the base and every ring STS and
    # exit-copy LDS addresses that CTA's own window. False: the plain base (every older capture).
    rank_base: bool = False
    # Ring policy ("early+recent" | "early"), storage ("smem" | "global"), scope ("loops" | "all").
    policy: str = RING_POLICY_EARLY_RECENT
    storage: str = RING_STORAGE_DEFAULT
    scope: str = RING_SCOPE_DEFAULT
    # "early" clamp state: UP predicate index (when free), or fallback "uvimnmx"/"ushf".
    up_clamp: Optional[int] = None
    early_mode: str = "up"
    # Optional second persistent batch bank + scoreboard for double-buffered zero-stall batching.
    bank2: tuple = ()
    sb2: Optional[int] = None
    # Global ring: high 32-bit half of UR_a pair, per-warp record word for buf_lo, discard ring,
    # and byte offset where aligned global ring space starts after records.
    ur_addr_hi: Optional[int] = None
    buf_lo_slot: Optional[int] = None
    discard_ring: bool = False
    records_end_bytes: int = 0
    # Persistent trailing bank pad registers zeroed once at entry when 7w/3w coalescing is active.
    pad_zeros: tuple = ()
    # Setup-only scratch URs (e.g. ur_w or ur_t in global early UP mode) not reserved body-wide.
    setup_only_urs: tuple = ()
    # Entry-only scratch UP predicate for global-ring static warp filters (not reserved body-wide).
    entry_up: Optional[int] = None

    @property
    def is_global(self) -> bool:
        return self.storage == RING_STORAGE_GLOBAL

    @property
    def is_early(self) -> bool:
        return self.policy == RING_POLICY_EARLY

    def head_words(self, param_slot: Optional[int] = None) -> list:
        """``(slot word, unit)`` for each ring word the exit block's gather stores: the count
        word, plus ``buf_lo`` for global rings, or a drained ring's 4 head words (bytes
        written, waits written, the global warp index, the next chunk's byte count)."""
        if self.drain is not None:
            return [(self.start + k, f"UR{u}") for k, u in enumerate(
                (self.ur_p, self.drain.ur_waits, self.ur_w, self.drain.ur_due))]
        out = [(self.count, f"UR{self.ur_p}")]
        if self.is_global and self.buf_lo_slot is not None and self.buf_lo_slot >= 0:
            src = f"c[0x0][{hex(param_slot)}]" if param_slot is not None else f"UR{self.ur_base}"
            out.append((self.buf_lo_slot, src))
        return out

    def raw_word_offsets(self) -> list:
        """Every slot word the ring owns: ring words, count word, shadow words in control mode;
        global ring metadata words; or a drained ring's head words."""
        if self.is_global:
            return [w for w, _unit in self.head_words()]
        if self.drain is not None:
            return [w for w, _unit in self.head_words()]
        out = list(range(self.start, self.start + self.words)) + [self.count]
        if self.shadow_start >= 0:
            out += list(range(self.shadow_start, self.shadow_start + self.words))
        return out

    @property
    def exit_spares(self) -> bool:
        """Does the exit block want the copy's spare registers: for the lanes copy, or
        for a drained ring's pool take? Global rings copy nothing at EXIT."""
        if self.is_global:
            return False
        return self.drain is not None or self.copy_mode != "single"

    @property
    def slots(self) -> int:
        return self.bytes // (4 * self.batch_words)

    @property
    def words(self) -> int:
        return self.bytes // 4

    @property
    def mask(self) -> int:
        return self.bytes - 1

    def unit_names(self) -> tuple:
        setup_only = set(self.setup_only_urs)
        urs = [self.ur_p, self.ur_base, self.ur_a, self.ur_w, self.ur_t]
        if self.is_global:
            urs.append(self.ur_base + 1)
        if self.ur_addr_hi is not None:
            urs.append(self.ur_addr_hi)
        seen_ur = []
        for u in urs:
            if u is not None and int(u) >= 0 and int(u) not in setup_only and int(u) not in seen_ur:
                seen_ur.append(int(u))
        out = [f"UR{u}" for u in seen_ur]
        if self.policy == RING_POLICY_EARLY and self.early_mode == "up" and self.up_clamp is not None:
            out.append(f"UP{self.up_clamp}")
        if self.r_setup is not None and self.r_setup >= 0:
            out.append(f"R{self.r_setup}")
        # A local ring's fold scratch is dead only across its batch, as the batch registers are,
        # and like them it stays out of every home (a home there would lose its clock to a fold).
        fold_regs = tuple(b.fold_tmp for b in self.batches if getattr(b, "fold_tmp", None) is not None)
        all_regs = tuple(dict.fromkeys(tuple(self.regs) + tuple(self.bank2) + fold_regs))
        out += [f"R{r}" for r in all_regs]
        if self.drain is not None:
            out += list(self.drain.unit_names())
        return tuple(out)

    def record(self) -> dict:
        """The document's ``shards[].ring``."""
        urs = [u for u in (self.ur_p, self.ur_base, self.ur_a) if u is not None and u >= 0]
        return {"bytes": self.bytes, "batch_words": self.batch_words,
                "slots": self.slots, "prefix_slots": self.prefix_slots, "start": self.start,
                "count": self.count, "count_limit_bytes": 1 << 32,
                "sb": self.sb, "sb_shared": self.sb_shared,
                "bump_first": self.bump_first,
                "copy_mode": self.copy_mode,
                "local_regs": self.local_regs,
                "shadow_start": self.shadow_start,
                "auto": self.auto, "auto_note": self.auto_note,
                "block_dims": list(self.block_dims),
                "regs": [f"R{r}" for r in self.regs],
                "urs": [f"UR{u}" for u in urs],
                "ring0": self.ring0, "shmem": self.shmem,
                "shmem_ring": self.shmem_ring,
                "static_bytes": self.static_bytes, "alloc": self.alloc,
                **({"policy": self.policy} if self.policy != RING_POLICY_EARLY_RECENT else {}),
                **({"early_mode": self.early_mode} if self.policy == RING_POLICY_EARLY else {}),
                **({"storage": self.storage} if self.storage != RING_STORAGE_DEFAULT else {}),
                **({"scope": self.scope} if self.scope != RING_SCOPE_DEFAULT else {}),
                **({"buf_lo_slot": self.buf_lo_slot} if self.buf_lo_slot is not None else {}),
                **({"records_end_bytes": self.records_end_bytes} if self.records_end_bytes else {}),
                **({"discard_ring": True} if self.discard_ring else {}),
                **({"sb2": self.sb2} if self.sb2 is not None else {}),
                **({"rings": self.rings, "select_warp": self.select_warp}
                   if self.select_warp is not None else {}),
                # The reader takes the tag from these low bits of word 0 (absent: all 32).
                **({"tag_bits": self.tag_bits} if self.tag_bits else {}),
                # The drain's plan, which the reader needs (absent: no drain).
                **({"drain": self.drain.record()} if self.drain is not None else {}),
                # The base carries the CTA's cluster rank (absent: the plain base)
                **({"rank_base": True} if self.rank_base else {}),
                "batches": [{"tag": b.tag, "block": b.block,
                             "first_row": b.first_row,
                             "last_row": b.last_row, "words": b.words,
                             "regs": [f"R{r}" for r in b.regs],
                             "pids": list(b.pids),
                             "tail_after": b.tail_after,
                             **({"sb": b.sb} if b.sb is not None else {}),
                             **({"packed": True} if b.packed else {}),
                             "samples": [dict(smp) for smp in b.samples]}
                            for b in self.batches]}


@dataclass
class LoopPlan:
    """One loop's start clock and iteration counter (THE LOOP CLOCK, ``loops: "last"``).

    Both registers are zeroed once in the entry block, so a warp that never enters the loop
    stores 0 (unfired). At every entry, a before-insert at the header row that only the
    fall-through entry runs (the back edge lands ON the header row) zeroes the counter and
    reads SR_CLOCKLO into the start register; before every latch (one runs per iteration) the
    counter adds 1. The exit block stores both words. ``reg_count`` and ``reg_start`` are
    "URk" or "Rk"; ``scratch`` is the R a UR start passes through (CS2R then R2UR), None for a
    direct CS2UR or an R start. ``pids``: the points of this shard inside the loop body;
    ``every``: those that run once in every iteration, the only ones that end the box.

    THE LOOP STORE: in a direct capture the two registers are the loop's only inside its
    body, so neither is zeroed at entry and the exit block stores neither. Our rows at ``ends``
    (``[(row, "before" | "after")]``) store both words there; ``stores`` holds each site's
    registers once ``direct.place_loop_stores`` found them.

    THE PASS STORE: a direct capture's loop whose latches cannot count its iterations
    counts its passes behind ``pass_row``, a row of the header's own block, and stores its words
    there in every pass, with the clock word ``last``: that pass's own clock. ``starts``: the
    rows its start rows go in front of, where that is not the header alone."""
    header: int
    latches: tuple
    count: int                      # clock word: iterations of the warp's last entry
    start: int                      # clock word: the clock just before that entry
    reg_count: str
    reg_start: str
    scratch: Optional[str] = None
    direct: bool = False            # the start is one CS2UR.32 into its UR
    pids: tuple = ()
    every: tuple = ()
    cost: int = 0                   # issue cycles per iteration (set by the emitter)
    entry_cost: int = 0             # issue cycles per entry (set by the emitter)
    ends: tuple = ()
    stores: tuple = ()
    pass_row: Optional[int] = None
    last: Optional[int] = None      # clock word: the clock of the warp's last pass
    starts: tuple = ()

    def names(self) -> tuple:
        return (self.reg_count, self.reg_start)

    def words(self) -> list:
        return [w for w in (self.count, self.start, self.last) if w is not None]

    def word_regs(self) -> list:
        """``[(clock word, register)]``: what the exit block stores."""
        return [] if self.ends else [(self.count, self.reg_count), (self.start, self.reg_start)]


@dataclass
class KtimePlan:
    """Everything the runner needs, before any GPU touch."""
    arch: str
    kernel: str
    function: str
    points: list[PlannedPoint]
    shards: int
    warp_slots: int                      # warp slots in the buffer
    words_per_warp: int                  # META_WORDS + clock slots
    param_slot: Optional[int] = None     # appended-param c[0x0] offset
    warps: WarpFilter = field(default_factory=WarpFilter)
    # Words of per-SM counters between the header and slot 0 (a counted SM-range filter).
    table_words: int = 0
    epilogue_note: str = ""
    warnings: list[str] = field(default_factory=list)


def slot0_offset(table_words: int = 0) -> int:
    """Byte offset of warp slot 0: the header, then the counter table."""
    return FILE_HEADER + 4 * int(table_words)


def buf_bytes(plan: KtimePlan) -> int:
    return (slot0_offset(plan.table_words)
            + 4 * plan.words_per_warp * plan.warp_slots)


def pair_const(shape: str, pre_stall: int) -> int:
    """Constant non-wait cycles in a pair's (post - pre). Bracket: stall(pre) + 1. A
    wait-move's fetches are back to back: max(stall, 2). The pre stall is
    CS2R_TO_R2UR_FLOOR when an immediate courier follows, or that stall reads as wait; the
    courier's own R2UR row is counted by the emitter's span ledger."""
    if shape == SHAPE_WAITMOVE:
        return max(pre_stall, 2)
    return pre_stall + 1


def schema_ports(arch, ics):
    """The port rule, first tier: the (port, register) keys the arch's schema names per row
    (sass-isa/tools/reuse_ports.py: ``reuse_bit`` = 122 + port). -> ``(named, reason)``:
    ``named[r]`` is the row's reuse-port GPR reads (empty when none), or None where the
    schema is silent and the learned map answers. ``named`` is None with a ``reason`` when
    the schema or accessor is unreachable. Reached through the ``_extern`` seam."""
    if not arch or not ics:
        return None, "no arch or no rows"
    try:
        from lineinfo_split import _extern
        mod = _extern.import_from_tools(_extern.tools_dir(), "reuse_ports",
                                        RuntimeError)
        rp = mod.load(str(arch), root=_extern.solver_root())
    except Exception as e:  # refusal in words
        return None, f"reuse ports from the schema unavailable: {e}"
    out = []
    for ic in ics:
        row = rp.ports(int(ic))
        out.append(None if row.reason is not None else
                   tuple((r.port, r.reg) for r in row.reads if r.kind == "R"))
    return out, None


def pre_pid(pid: int) -> int:
    """Slot-map key of a pair point's pre stamp: -p-1 (points own pid >= 0), everywhere."""
    return -pid - 1


# Producer-stamp keys sit below every pre key, so ``key_owner`` tells a point's three stamps
# apart.
PROD_KEY_BASE = 1 << 20


def prod_pid(pid: int) -> int:
    """Slot-map key for a point's PRODUCER STAMP."""
    return -pid - 1 - PROD_KEY_BASE


def key_owner(key: int) -> tuple:
    """``(pid, "post" | "pre" | "prod")`` for a slot-map key."""
    if key >= 0:
        return key, "post"
    if key <= -1 - PROD_KEY_BASE:
        return -key - 1 - PROD_KEY_BASE, "prod"
    return -key - 1, "pre"


def point_homes(pp, shared: bool = False) -> list:
    """The homes one planned point stores: pre, post, producer, None left out. A stamp riding
    another point's capture is that point's to store; ``shared=True`` lists it too."""
    out = []
    if pp.home_pre is not None and (shared or not getattr(pp, "pre_shared", False)):
        out.append(pp.home_pre)
    if pp.home is not None and (shared or not getattr(pp, "stamp_shared", False)):
        out.append(pp.home)
    hp = getattr(pp, "home_prod", None)
    if hp is not None and (shared or not getattr(pp, "prod_shared", False)):
        out.append(hp)
    return out


class WaivedWarning(str):
    """One waived pair's warning (pristine._warning): its words, the pair they name (``pair``:
    ``(key, copy)``, what pristine.dedupe_waived warns once by) and how much of it they name
    (``score``: its rows found in the original and their source lines). A ``str`` everywhere
    else (JSON, the warning codes). It lives in an engine module so the build memo's
    restricted unpickler admits it."""
    pair = None
    score = 0

    def __new__(cls, text, pair=None, score=0):
        self = super().__new__(cls, text)
        self.pair, self.score = pair, int(score)
        return self


# What probe mode needs of a source that nothing has checked: probe_source.py refuses a
# __trace__ call and these block rows, and inline SASS refuses a build whose timed kernel reaches
# no block. The transform reads the source as the kernel's own build compiles it, each
# __ref__ block lowered to its else branch (inline_sass.rewrite.scan_as_built), so the reference
# branch is exempt. The probe clause names it (preflight.probe_clause).
PROBE_SOURCE_NEEDS = ("a source with no __trace__ calls whose __sass__ blocks, if any, hold no "
                      "EXIT, .word, .mark, .begin, .end or #NAME row and include one the timed "
                      "kernel reaches (nothing in a __ref__ block's reference branch counts)")
# The pointer every SASS-level refusal ends with (refusal_text puts it on a line of its own, and
# blockers.py and liveness.py in brackets). It is the last line of a capped scheduler refusal and
# goes whole or not at all, so it only hedges those needs, which keeps it true for every source. A
# source with blocks builds them through inline SASS and its checks, so it does not say "without
# the SASS verifier".
PROBE_POINTER = ('source-level timing instead: ktime {capture_mode: "probe"}, which may refuse '
                 '__trace__ calls and __sass__ blocks')

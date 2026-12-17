"""D21 THE RING DRAIN: the shared-memory ring (D14) copied to global memory while the kernel runs.

The D14 ring keeps a warp's batches in shared memory and copies them out at EXIT, so a ring that
wraps keeps only its first and newest halves. Here the ring is a plain circle of
``DRAIN_CHUNKS`` equal chunks of ``Q`` bytes, and a batch tail copies every chunk that is due to
global memory with one bulk copy each (the rows ptxas emits for
``cp.async.bulk.global.shared::cta``; CUDA 13.4, the same on sm_90a, sm_100a and sm_120a):

    chunk k is due once the ring's byte count reaches (k + 2) * Q (``ur_due``):
        DEPBAR.LE SB0, 0x0                    every earlier copy has finished reading
        MEMBAR.ALL.CTA ; FENCE.VIEW.ASYNC.S   our STS rows are visible to the copy
        UBLKCP.G.S [chunk k's place], [ring chunk k % 4], Q / 16
        UTMACMDFLUSH                          commits the copy on SB0

Chunk k + 1 stays in shared memory as slack: the copy of k has a whole chunk of batches to finish
reading before its ring chunk is written again, and the next copy waits for it first. A tail that
may not copy (``RingDrainPlan.deferred``) leaves the due chunk to a later tail, and then every
block waits for its own last copy before it leaves (``settles_copies``), because no deferred tail
would wait for it; a chunk the ring overwrote before any tail copied it is lost, and the warp's
head says so. The exit block copies what is left.

**No wait is lost silently.** Each batch head adds the waits its batch writes to the warp's
``ur_waits`` (one uniform add beside the ring's byte count), so the head knows every wait the
warp wrote. The reader counts the waits in the chunks that came back, and the difference is the
lost waits, whatever lost them: a full pool, an overwritten chunk, or a bug.

**Where a chunk goes (5b, plan-5b.md, approved 2026-11-22; layout as in the S3 design).** A
single slot counter shared by a grid that crosses together is throughput-bound, about 0.75 takes
per cycle on a B200, so every warp first gets fixed places that need no atomic:

- chunks 0 to F - 1 of warp w go to the fixed buffer, chunk-major: chunk k at
  ``(k * N + w + 1) * Q``. The first Q bytes are the header (word 0: rows used after row 0, one
  RED.MAX at each warp's exit), so KernelBox's ``count_prefixed`` read-back returns row 0 whole
  and then only the rows some warp wrote.
- chunk F and later take pool slots, ``DRAIN_GROUP_SLOTS`` per atomic, taken and broadcast at
  use. Slot s sits at ``(s + 1) * (Q + 16)``: Q bytes, then its owner (warp, chunk, magic). The
  pool's header is word 0, the counter, and it comes back with ``count_prefixed`` too.
- when the pool is full, the chunk is lost: its copy is skipped, the head's pool-full bit is set,
  and its waits show as lost in the reader's count. A warp the pool refused takes no more slots,
  so the counter stops short; the reader sizes a second run from the heads instead, and it keeps
  every chunk as long as that pool fits the room the first run had (``resize_for_counter``).
- each warp's head is 4 words in its record slot: bytes written, waits written (bit 31: a chunk
  was overwritten; bit 30: the full pool refused a chunk), global warp index, ``ur_due``.

**Both buffers are read back as a record is (fix A).** The drained launch, shard 0's
measured one, reads its two buffers back in the run's one dispatch, beside every launch's record
and guard and the numeric gate's outputs, which every launch reads too (``size_for_run``). A
KernelBox that returns everything inline (a storeless one, 64 MiB by default) counts them all
against the run's read-back budget; then the room is that budget less the outputs and every
record and guard, the fixed rows take at most half of it,
F = floor(min(128 MiB, room / 2) / (N × Q)), at least 1, and the pool what they leave, at most
128 MiB. A KernelBox that stages a return past its inline cliff (1 MiB) on its volume does not
count such a return inline; where both buffers pass the cliff they ride it and each is weighed
alone against the budget, as a record past the cliff is (``sizelaw._in_room``), else both share
the room as above. The plan sizes the buffers once it knows its shards and the build sizes them
with the same function, so the two agree, and a drain that does not fit is refused by the plan,
whose ring is then copied at EXIT (``planner.plan_instrumentation``). Every buffer is bounded
by READBACK_CEILING too. On a B200 (probe 6, dispatch fe812d54962f) every chunk in fixed
places cost +0.9 % per warp over S1's per-warp regions, and the pool +265 cycles per copy with
groups of 8.

**SB0, shared with the kernel.** The copies count on SB0, the scoreboard ptxas gives every bulk
group. S1 (on a B200) left no other choice: with the flush's read barrier moved to SB4,
neither a wait on SB4 nor ``DEPBAR.LE SB0`` covered the copy, and both logs showed the race.
Sharing SB0 with the kernel's own bulk groups is safe, because a kernel's ``DEPBAR.LE SB0, N``
only gets stricter when our groups join the count (S1's mix.cu kept its tiles and our log). The
price is that our wait to zero also waits for the kernel's own in-flight bulk stores.

Kernel shapes that change the plan:

- **The open-group rule.** Between a kernel's shared-to-global bulk row and the UTMACMDFLUSH that
  commits it, our copy would join the kernel's group and our flush would commit it early. A tail
  inside such a window gets no copy block (``deferred``); a loop with no other tail is refused.
- **Other counts on SB0.** ``LDGDEPBAR`` commits cp.async groups that ``DEPBAR.LE SB0, N`` counts
  too, and a kernel row other than the flush may arm SB0 while the kernel waits for SB0 to fall
  to N > 0. In both, the order of those events against our groups is not measured, so the kernel
  is refused, with the row named.

This module plans only: the rows are spelled by ``ringdrain_rows`` from the plan.
"""
from dataclasses import dataclass, field, replace
import os
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..model import row_ref, rows_ref, uniform_store

DRAIN_CHUNKS = 4
# A chunk of 128 B is 4 to 16 batches. Smaller chunks copy more often than the per-copy cost
# (DEPBAR, fences, copy, flush) is worth; S1 measured up to 250 cycles per 1 KiB copy.
DRAIN_MIN_CHUNK_BYTES = 128
# The arches whose bulk-copy rows were assembled and disassembled with CUDA 13.4 (the the reported case
# design comment: sm_90a, sm_100a and sm_120a, and sm_103a with 30 UBLKCP.G.S rows). An arch
# leaves this list only with that evidence, never from memory.
DRAIN_ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
# Kernel rows that put shared-to-global bulk work in the open group a flush commits.
S2G_BULK_OPS = ("UBLKCP.G.S", "UTMASTG", "UTMAREDG", "UBLKRED.G.S")
FLUSH_OP = "UTMACMDFLUSH"
BULK_SB = 0                          # the bulk-group counter every flush arms
# Kernel rows that commit a non-bulk group which DEPBAR.LE SB0 counts as well.
OTHER_SB0_GROUP_OPS = ("LDGDEPBAR",)
# Rows after which a straight run of rows ends: a window must not span one.
_RUN_ENDS = ("BRA", "BRX", "JMP", "JMX", "RET", "EXIT", "CALL", "BREAK", "BSYNC", "WARPSYNC")
_DEPBAR_SB0 = re.compile(r"\bDEPBAR\.LE\s+SB0\s*,\s*(0x[0-9a-fA-F]+|\d+)")

MIB = 1 << 20
# The hybrid's sizes (5b). Probe 2 measured 1 slot per atomic at +4,100 cycles per copy and
# probe 6 groups of 8 at +265, so a warp takes its pool slots 8 at a time.
DRAIN_GROUP_SLOTS = 8
OWNER_BYTES = 16                     # a pool slot's owner: warp, chunk, magic, 0
OWNER_MAGIC = 0x4B524431             # "KRD1": a slot this run wrote
HEAD_WORDS = 4                       # bytes written, waits written, warp, ur_due
# In the waits-written word: a chunk was overwritten before any tail copied it (bit 31), and the
# full pool refused one of this warp's chunks (bit 30). The count below them cannot reach bit 30:
# a warp writes at most one wait per 4 B of its u32 byte count, so fewer than 2 ** 30 until that
# count wraps. Past the ring's 4 GiB limit the count may run into them, so the reader trusts
# neither the word nor its bits on a warp whose head shows the drain's ceiling (due_ceiling).
HEAD_OVERRUN_BIT = 1 << 31
HEAD_POOL_FULL_BIT = 1 << 30
HEAD_FLAG_BITS = HEAD_OVERRUN_BIT | HEAD_POOL_FULL_BIT


def due_ceiling(chunk_bytes: int) -> int:
    """The due count at which the copy block stops: due and due + 2Q
    stay below 2 ** 32, so a warp whose byte count nears the ring's 4 GiB limit leaves the
    block at once instead of wrapping due and reading every later chunk as overwritten. A head
    whose ``ur_due`` stands here tells the reader the drain stopped at the limit."""
    return (1 << 32) - 2 * chunk_bytes


# The most each buffer takes; the run's read-back budget bounds both below that (size_drain).
DRAIN_FIXED_BUDGET = 128 * MIB
DRAIN_POOL_BUDGET = 128 * MIB
# One output buffer comes back from KernelBox's volume read-back at most this large.
READBACK_CEILING = 256 * MIB

# The request key ``ring_drain`` (None: the process default, off unless ``KTIME_RING_DRAIN=1``),
# like D19's ``spill``. It changes nothing unless loops='ring' plans a ring.
RING_DRAIN_ENV = "KTIME_RING_DRAIN"


def validate(value) -> Optional[bool]:
    """``ring_drain`` as a request gives it: None or a bool, never coerced."""
    if value is not None and type(value) is not bool:
        from ..model import KtimeError
        raise KtimeError("ktime_selection", f"ring_drain must be true or false, not {value!r}",
                         {"option": "ring_drain", "value": value})
    return value


def resolve(value: Optional[bool]) -> bool:
    """Is the drain on for this build: the request's ``ring_drain``, else
    ``KTIME_RING_DRAIN=1``."""
    if value is not None:
        return bool(value)
    return (os.environ.get(RING_DRAIN_ENV) or "").strip() == "1"


def validate_pool_slots(value) -> Optional[int]:
    """``ring_drain_pool_slots`` as a caller gives it, a second run's pool sized from a first
    run's heads (``resize_for_counter``): None or a positive int, never coerced."""
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)
                              or value < 1):
        from ..model import KtimeError
        raise KtimeError("ktime_selection", f"ring_drain_pool_slots must be a positive "
                         f"integer, not {value!r}", {"ring_drain_pool_slots": value})
    return value


@dataclass(frozen=True)
class DrainSizes:
    """The drain's buffers for N warps and chunks of Q bytes."""
    n_warps: int
    chunk_bytes: int
    fixed_slots: int                # F: chunks 0 .. F-1 of each warp in the fixed buffer
    pool_slots: int                 # S
    # How the run reads the two buffers back (size_drain), which a second run's pool must fit
    # too (resize_for_counter): the inline room they share, the run's read-back budget that
    # bounds each alone, and the worker's inline cliff (None: every buffer comes back inline).
    # Every sizing sets all three; only the ring's own plan holds None in them, until the
    # planner sizes the drain (``plan_ring_drain``).
    readback_room: Optional[int]
    readback_alone: Optional[int]
    cliff: Optional[int]

    @property
    def head_bytes(self) -> int:
        """The heads' share of the record: 4 words per warp."""
        return 4 * HEAD_WORDS * self.n_warps

    @property
    def row_bytes(self) -> int:
        return self.n_warps * self.chunk_bytes

    @property
    def fixed_bytes(self) -> int:
        return self.chunk_bytes + self.fixed_slots * self.row_bytes

    @property
    def slot_bytes(self) -> int:
        return self.chunk_bytes + OWNER_BYTES

    @property
    def pool_bytes(self) -> int:
        return (self.pool_slots + 1) * self.slot_bytes

    @property
    def gpu_bytes(self) -> int:
        return self.fixed_bytes + self.pool_bytes + self.head_bytes

    def fixed_offset(self, chunk: int, warp: int) -> int:
        return (chunk * self.n_warps + warp + 1) * self.chunk_bytes

    def pool_offset(self, slot: int) -> int:
        return (slot + 1) * self.slot_bytes

    def fixed_return(self) -> dict:
        """KernelBox's read-back of the fixed buffer: the header and row 0, then the rows used."""
        return {"mode": "volume", "layout": "count_prefixed",
                "header_bytes": self.chunk_bytes + self.row_bytes, "record_bytes": self.row_bytes}

    def pool_return(self) -> dict:
        return {"mode": "volume", "layout": "count_prefixed",
                "header_bytes": self.slot_bytes, "record_bytes": self.slot_bytes}

    def record(self) -> dict:
        return {"n_warps": self.n_warps, "chunk_bytes": self.chunk_bytes,
                "fixed_slots": self.fixed_slots, "pool_slots": self.pool_slots,
                "fixed_bytes": self.fixed_bytes, "pool_bytes": self.pool_bytes,
                "head_bytes": self.head_bytes, "gpu_bytes": self.gpu_bytes,
                "readback_room": self.readback_room, "readback_alone": self.readback_alone,
                "cliff": self.cliff}

    @classmethod
    def from_record(cls, rec: Mapping) -> "DrainSizes":
        """The sizes a build's record names (``record``), as the runner and the reader read
        them back. It reads ``n_warps``, ``chunk_bytes``, ``fixed_slots``, ``pool_slots``,
        ``readback_room``, ``readback_alone`` and ``cliff`` (which may hold None), and derives
        the recorded ``fixed_bytes``, ``pool_bytes``, ``head_bytes`` and ``gpu_bytes``. A record
        without a key it reads raises a KeyError that names the key, which the runner meets as
        it lays out the runs, before any dispatch (no run of an older drain was ever made,
        review round 21)."""
        cliff = rec["cliff"]
        return cls(int(rec["n_warps"]), int(rec["chunk_bytes"]), int(rec["fixed_slots"]),
                   int(rec["pool_slots"]), int(rec["readback_room"]), int(rec["readback_alone"]),
                   None if cliff is None else int(cliff))

    def pool_ceiling(self, pool_bytes: int) -> int:
        """The most bytes a pool of ``pool_bytes`` may take in this run, a second run's too:
        past the worker's inline cliff it rides the volume and is bounded by the run's
        read-back budget alone, as a record past the cliff is; at or below it, it comes back
        inline in what the fixed buffer leaves of the room (``size_drain``)."""
        alone = _alone(self.readback_alone)
        if self._pool_alone(pool_bytes):
            return alone
        return min(alone, self.readback_room) - self.fixed_bytes

    def _pool_alone(self, pool_bytes: int) -> bool:
        """Is a pool of ``pool_bytes`` bounded by itself, on the volume?"""
        return _rides_volume(pool_bytes, self.cliff)


def _alone(readback_alone: int) -> int:
    """The most one buffer reads back by itself: the run's read-back budget, at most
    READBACK_CEILING."""
    return min(READBACK_CEILING, readback_alone)


def _row_0_refusal(need: int, left: int, *, n_warps: int, chunk_bytes: int, budget: int,
                   shared: bool, ceiling_cut: bool) -> str:
    """Why row 0 does not fit ``left``: with ``shared``, the room it and the pool's header slot
    share beside the rest of the dispatch (inline), else the bound of a buffer by itself (on the
    volume): the run's ``budget``. With ``ceiling_cut``, READBACK_CEILING is that bound, or cuts
    the room."""
    if shared:
        text = f"row 0 and the headers ({need} B "
    else:
        text = f"row 0 and its header ({need} B "
    text += f"for {n_warps} recorded warps of {chunk_bytes} B chunks) do not fit the {left} B "
    if ceiling_cut:
        text += "any one buffer may read back"
    elif shared:
        text += f"the run's {budget} B read-back budget leaves"
    else:
        text += "read-back budget, which bounds row 0 by itself here"
    return text


def _second_run_refusal(first: DrainSizes, asked: int, pool: int, ceiling: int) -> str:
    """Why a second run's pool of ``pool`` bytes, the ``asked`` slots in whole groups with the
    header slot, does not fit the ``ceiling`` it has: inline what the fixed buffer leaves of the
    room, else the bound of a buffer by itself (on the volume)."""
    budget = first.readback_alone
    text = (f"the first run asked for {asked} pool slots, {pool} B once rounded up to whole "
            f"groups with their header, but a second run leaves its pool {ceiling} B")
    if first._pool_alone(pool) and budget > READBACK_CEILING:
        text += ", the most any one buffer may read back,"
    return f"{text} of the run's {budget} B read-back budget"


def _rides_volume(nbytes: int, cliff: Optional[int]) -> bool:
    """Does a buffer of ``nbytes`` ride the worker's volume, outside the dispatch's inline count
    (``mcp_exec._plain_return``: past the inline cliff, a count-prefixed one too)? ``cliff``
    None: the worker returns everything inline."""
    return cliff is not None and nbytes > cliff


def size_drain(n_warps: int, chunk_bytes: int, *, readback_room: int, readback_alone: int,
               cliff: Optional[int]) -> Tuple[Optional[DrainSizes], Optional[str]]:
    """The buffers of one run, or ``(None, why)``. Row 0 holds one chunk per warp whatever the
    budget, so it and the header must fit by themselves.

    Each buffer is read back as a record is (``size_for_run``). Where the worker stages a
    return past its inline ``cliff`` on its volume and both buffers pass it at their most, both
    ride the volume and each is bounded alone by ``readback_alone``, the run's read-back budget
    (at most READBACK_CEILING). Otherwise both come back inline in ``readback_room``, what the
    run's one dispatch leaves of that budget beside the numeric gate's outputs and every inline
    record and guard: the fixed rows take at most half of it and leave the pool at least its
    header slot, and the pool takes the rest."""
    if n_warps < 1:
        return None, f"the launch has {n_warps} warps"
    row = n_warps * chunk_bytes
    first = chunk_bytes + row
    slot = chunk_bytes + OWNER_BYTES
    alone = _alone(readback_alone)
    # both buffers on the volume, each bounded alone, where both pass the cliff
    fixed = min(max(1, DRAIN_FIXED_BUDGET // row), (alone - chunk_bytes) // row)
    pool = min(DRAIN_POOL_BUDGET, alone) // slot * slot
    on_volume = (fixed >= 1 and _rides_volume(chunk_bytes + fixed * row, cliff)
                 and _rides_volume(pool, cliff))
    # Else inline, sharing the room with the pool's header slot; a buffer that rides the
    # volume after all is counted anyway, unless row 0 would ride it and pass the budget there.
    # The room the rest of the dispatch leaves can be below 0, which is named as 0.
    room = min(readback_room, alone)
    shared = not on_volume and not (_rides_volume(first, cliff) and first > alone)
    need, left = (first + slot, room) if shared else (first, alone)
    if need > left:
        return None, _row_0_refusal(
            need, max(0, left), n_warps=n_warps, chunk_bytes=chunk_bytes,
            budget=readback_alone, shared=shared,
            ceiling_cut=(readback_room if shared else readback_alone) > READBACK_CEILING)
    if not on_volume:
        fixed = min(max(1, min(DRAIN_FIXED_BUDGET, room // 2) // row),
                    (room - slot - chunk_bytes) // row)
        pool = min(pool, room - chunk_bytes - fixed * row)
    return DrainSizes(n_warps, chunk_bytes, fixed, pool // slot - 1, readback_room,
                      readback_alone, cliff), None


def resize_for_counter(first: DrainSizes, asked: int
                       ) -> Tuple[Optional[DrainSizes], Optional[str]]:
    """The second run's sizes after a first run that lost chunks: its pool holds every slot the
    first run's trusted heads asked for: each warp's pool chunks in whole groups
    (``ringdrain_read.drain_lost_note``). The pool must fit as the first run's did, since a
    second run of the same build reads back the same way (``DrainSizes.pool_ceiling``)."""
    groups = -(-asked // DRAIN_GROUP_SLOTS)
    slots = max(first.pool_slots, groups * DRAIN_GROUP_SLOTS)
    pool = (slots + 1) * (first.chunk_bytes + OWNER_BYTES)
    ceiling = first.pool_ceiling(pool)
    if pool > ceiling:
        return None, _second_run_refusal(first, asked, pool, ceiling)
    return replace(first, pool_slots=slots), None


def ring_budget_error(why: str):
    """The refusal of a drained ring whose buffers do not fit the run that reads them back
    (``size_for_run``, ``resize_for_counter``), as the planner and the builder raise it."""
    from ..model import KtimeError
    return KtimeError("ktime_ring_budget", f"the drained ring (D21, ring_drain): {why}",
                      {"ring_drain": why})


def readback_bound(launches, *, warp_slots: int = 0, table_words: int = 0) -> dict:
    """``size_drain``'s bound in the run's one dispatch (fix A): the run's read-back
    budget (``runner.readback_budget_bytes``, the request's readback_bytes in effect), the
    worker's inline cliff (``preflight.outputs_cliff``), and the inline room left beside the
    numeric gate's outputs, which the base and every launch read (``preflight.outputs_share``),
    and beside each launch's record and guard that comes back inline (a record at or below the
    cliff: ``runner.checked_args`` counts it before any guard). ``launches``: every shard of the
    build, the duration shard too, of ``warp_slots`` recorded warps."""
    from .. import preflight, runner
    budget = runner.readback_budget_bytes()
    cliff = preflight.outputs_cliff()
    launches = list(launches)
    room = budget - (preflight.outputs_share(launches=len(launches)) or 0)
    for sh in launches:
        record = 4 * runner.launch_words(table_words, warp_slots, sh.words_per_warp)
        if not _rides_volume(record, cliff):
            room -= record + runner.GUARD_BYTES
    return dict(readback_alone=budget, cliff=cliff, readback_room=room)


def size_for_run(chunk_bytes: int, warp_slots: int, warps, launches, *, table_words: int = 0
                 ) -> Tuple[Optional[DrainSizes], Optional[str]]:
    """The drained shard's buffers for the run that reads them back, or ``(None, why)``: for
    the warps the record holds (``warp_slots``, ``first_warps_refusal`` of the final
    ``warps``), within ``readback_bound(launches)``. The planner sizes them with this once it
    knows its shards, and the builder again from the same plan, so the two agree on the sizes
    and on the refusal (``planner.plan_instrumentation``)."""
    why = first_warps_refusal(warps)
    if why is not None:
        return None, why
    return size_drain(warp_slots, chunk_bytes, **readback_bound(
        launches, warp_slots=warp_slots, table_words=table_words))


@dataclass(frozen=True)
class DrainSite:
    """The registers a tail's copy block borrows for the pool: an even pair for the counter's
    address, one more for the value, and a predicate for the one lane that takes. None of them
    is live at the tail (the batch's own registers once its STS have read them, or registers the
    kernel does not use there)."""
    pair: int
    r: int
    p: int


@dataclass
class RingDrainPlan:
    """One shard's drain (D21)."""
    sizes: DrainSizes
    ur_dst: int                     # even: the copy's destination, UR n and UR n + 1 (scratch)
    ur_slot: int                    # the pool hand: the next slot; empty when a multiple of 8
    ur_waits: int                   # waits this warp wrote, and the two HEAD_FLAG_BITS
    ur_due: int                     # the byte count at which the next chunk is due
    up: int                         # the due test, then the block's own tests
    # tag -> the registers its block borrows for the pool; a tag with none defers pool chunks
    sites: Dict[int, DrainSite] = field(default_factory=dict)
    no_take: Dict[int, str] = field(default_factory=dict)
    # tag -> why that tail gets no copy block (a later tail copies its due chunks)
    deferred: Dict[int, str] = field(default_factory=dict)
    # tag -> the waits its batch writes, added to ur_waits at its head
    waits: Dict[int, int] = field(default_factory=dict)
    # the tags of each loop in which no tail can take a pool slot: from chunk F on, the chunks
    # written there wait for a tail after the loop, and the ring may overwrite them first
    no_pool_loops: List[List[int]] = field(default_factory=list)
    # c[0x0] offsets of the fixed and pool buffers' appended pointers and of the memory
    # descriptor (cfgfacts), set by the builder once the parameters are appended
    fixed_param: int = 0
    pool_param: int = 0
    desc_param: int = 0
    chunks: int = DRAIN_CHUNKS
    group: int = DRAIN_GROUP_SLOTS

    @property
    def chunk_bytes(self) -> int:
        return self.sizes.chunk_bytes

    def unit_names(self) -> tuple:
        return (f"UR{self.ur_dst}", f"UR{self.ur_dst + 1}", f"UR{self.ur_slot}",
                f"UR{self.ur_waits}", f"UR{self.ur_due}", f"UP{self.up}")

    def record(self) -> dict:
        return {"chunk_bytes": self.chunk_bytes, "chunks": self.chunks, "group": self.group,
                "sizes": self.sizes.record(),
                "ur_dst": self.ur_dst, "ur_slot": self.ur_slot, "ur_waits": self.ur_waits,
                "ur_due": self.ur_due, "up": self.up, "fixed_param": self.fixed_param,
                "pool_param": self.pool_param, "desc_param": self.desc_param,
                "sites": {str(t): [s.pair, s.r, s.p] for t, s in sorted(self.sites.items())},
                "no_take": {str(t): why for t, why in sorted(self.no_take.items())},
                "deferred": {str(t): why for t, why in sorted(self.deferred.items())},
                "waits": {str(t): n for t, n in sorted(self.waits.items())},
                "no_pool_loops": [list(tags) for tags in self.no_pool_loops]}

    def can_overwrite(self) -> bool:
        """Whether some tail may leave a due chunk behind. When every tail copies every due
        chunk, at most one batch is written between copies, so no chunk is ever overwritten,
        and an overwrite the head reports is a drain bug."""
        return bool(self.deferred or self.no_take)

    @property
    def settles_copies(self) -> bool:
        """Whether each copy in a tail's block waits for itself, so the block leaves none in
        flight. Otherwise a block leaves its last copy in flight, and the next block's DEPBAR
        waits for it before the ring writes that chunk again, because at most one batch is
        written between due tails. A deferred tail runs no block, so with one in the kernel the
        copy could still be reading the chunk when the ring writes it again (a tail without a
        pool slot does run the DEPBAR)."""
        return bool(self.deferred)


def _batches(tags: Sequence[int]) -> str:
    tags = sorted(tags)
    return f"batch {tags[0]}" if len(tags) == 1 else f"batches {tags}"


def refused_note(why: str) -> str:
    """The build warning (ring_drain_refused) of a ring the drain does not take."""
    return (f"ring drain off: {why}. The ring is copied once at exit instead (D14.5), so a ring "
            f"that wraps keeps only its first and newest halves (D21)")


def deferred_notes(plan: RingDrainPlan) -> List[str]:
    """The build warnings (ring_drain_deferred) of tails that may leave a due chunk to a later
    tail: those with no copy block, those with no pool registers, and the loops in which no tail
    takes a pool slot. The lost line names this warning when the ring overwrote a chunk."""
    out = []
    for kind, of in (("deferred", plan.deferred), ("no_take", plan.no_take)):
        by_why: Dict[str, List[int]] = {}
        for tag, why in sorted(of.items()):
            by_why.setdefault(why, []).append(tag)
        for why, tags in by_why.items():
            if kind == "deferred":
                out.append(f"ring drain: no copy at the tail of {_batches(tags)}, because "
                           f"{why}, so a later tail may copy the chunks due there (D21)")
            else:
                out.append(f"ring drain: no pool slot at the tail of {_batches(tags)} "
                           f"({why}), so from chunk {plan.sizes.fixed_slots} on a chunk due "
                           f"there waits for a tail that can take one (D21)")
    for tags in plan.no_pool_loops:
        out.append(f"ring drain: no tail in the loop of {_batches(tags)} can take a pool slot, "
                   f"so from chunk {plan.sizes.fixed_slots} on the loop's chunks wait for a tail "
                   f"after the loop and the ring may overwrite them first; the lost line counts "
                   f"their waits (D21)")
    return out


def _split_guard(text: str) -> Tuple[str, str]:
    """A row's guard and the rest: ``@!P0 UTMASTG.1D [UR8], [UR4]`` gives ``("@!P0",
    "UTMASTG.1D [UR8], [UR4]")``, and a row without one ``("", text)``."""
    words = text.strip().split(maxsplit=1)
    if words and words[0].startswith("@"):
        return words[0], words[1] if len(words) > 1 else ""
    return "", text.strip()


def opcode(text: str) -> str:
    """The opcode with its modifiers, without a guard: ``@!P0 UTMASTG.1D [UR8], [UR4]`` gives
    ``UTMASTG.1D``."""
    words = _split_guard(text)[1].split()
    return words[0].rstrip(";") if words else ""


def _is(op: str, names: Sequence[str]) -> bool:
    return any(op == n or op.startswith(n + ".") for n in names)


def batch_waits(samples: Sequence[Mapping]) -> int:
    """The waits one batch writes: one per point it records, as the ring's reader counts them
    (``report_stats.decode_smem_ring`` makes one sample per pid per batch from every role but a
    producer's). The head adds this to ``ur_waits`` and the reader counts it again in the chunks
    that came back."""
    return len({int(s["pid"]) for s in samples if s["role"] != "prod"})


def open_bulk_windows(texts: Sequence[str]) -> Tuple[List[Tuple[int, int]], Optional[str]]:
    """Each run of kernel shared-to-global bulk rows with the flush that commits it, as
    ``(first bulk row, flush row)``. A tail inserted before any row in ``(first, flush]`` lands
    in the open group. The flush must close the group in the same straight run of rows: a branch
    or EXIT inside the window, or a bulk row no flush follows, gives the reason instead. A flush
    that may not run when the bulk rows did (``_flush_doubt``) leaves the group open, so the
    window runs on to a flush that surely commits it."""
    windows: List[Tuple[int, int]] = []
    first = None
    maybe = None     # (row, doubt) of a guarded flush in the open run that may not commit it
    guards: set = set()
    for row, text in enumerate(texts):
        op = opcode(text)
        if _is(op, S2G_BULK_OPS):
            if first is None:
                first, guards, maybe = row, set(), None
            guards.add(_split_guard(text)[0])
        elif op == FLUSH_OP:
            if first is None:
                continue
            doubt = _flush_doubt(texts, first, row, guards)
            if doubt is None:
                windows.append((first, row))
                first = None
            else:
                maybe = (row, doubt)
        elif first is not None and _is(op, _RUN_ENDS):
            return windows, (f"the kernel's bulk row {row_ref(first)} is not committed before "
                             f"{op} at row {row_ref(row)}, so its open group's extent is unknown"
                             + _maybe_note(texts, maybe))
    if first is not None:
        return windows, (f"the kernel's bulk row {row_ref(first)} is never committed by "
                         f"{FLUSH_OP}" + _maybe_note(texts, maybe))
    return windows, None


def _maybe_note(texts: Sequence[str], maybe: Optional[Tuple[int, str]]) -> str:
    """What a refusal adds when a guarded flush sat in the open run: the drain could not show
    that it runs whenever the bulk rows ran (``_flush_doubt``), so it does not count it."""
    if maybe is None:
        return ""
    flush, doubt = maybe
    return (f"; the guarded {FLUSH_OP} at row {row_ref(flush)} "
            f"({_split_guard(texts[flush])[0]}) is not counted, because {doubt}")


def _flush_doubt(texts: Sequence[str], first: int, flush: int, bulk_guards: set
                 ) -> Optional[str]:
    """Why the flush at row ``flush`` may not commit the bulk rows from row ``first`` (their
    guards ``bulk_guards``, "" for none), or None when it surely does. An unguarded flush does.
    A guarded one does only when every bulk row carries the same guard and no row from ``first``
    to the flush names the guard's predicate, or the whole predicate file (PR or UPR), outside
    its own guard. The drain does not tell a row that reads a predicate from one that writes it,
    so a row that names it may have changed it, and the predicate may then be false at the flush
    while the group is open."""
    guard = _split_guard(texts[flush])[0]
    if not guard:
        return None
    if bulk_guards != {guard}:
        return "its guard is not the bulk rows' guard"
    pred = guard.lstrip("@!")
    names = re.compile(rf"\b({re.escape(pred)}|U?PR)\b")
    for r in range(first, flush):
        named = names.search(_split_guard(texts[r])[1])
        if named:
            return (f"row {row_ref(r)} names {named.group(1)}, and the drain does not tell a "
                    f"row that reads a predicate from one that writes it")
    return None


def first_warps_refusal(wf) -> Optional[str]:
    """Why a warp filter's recorded warps are not global warps 0 to N - 1, or None. The drain
    lays a warp's chunks out by its global index and treats a warp at or past N as unrecorded,
    so only every warp, or the CTAs from 0 up to some K, keeps a recorded warp's chunks."""
    if not wf:
        return None
    ctas = getattr(wf, "ctas", None)
    others = [name for name in ("smids", "max_warps", "early", "late", "tail_ctas",
                                "warp_in_cta", "warp_ranges", "cta_ranges")
              if getattr(wf, name, None) is not None]
    if ctas is not None and int(ctas[0]) == 0 and not others:
        return None
    named = others + (["ctas"] if ctas is not None and int(ctas[0]) != 0 else [])
    return (f"the warp filter ({', '.join(named)}) records warps other than the first N by "
            f"global index, and the drain lays chunks out by global warp; record every warp, "
            f"or the CTAs from 0 (warps.ctas [0, K])")


def drain_refusal(texts: Sequence[str], *, arch: str, ring_bytes: int,
                  select_warp: Optional[int] = None,
                  counted: bool = False, sb0_rows: Sequence[int] = (),
                  bump_first: bool = False, warp_filter=None) -> Optional[str]:
    """Why the drain cannot run on this kernel and ring, or None. Every reason names what a
    person can change or what evidence is missing. ``sb0_rows``: kernel rows other than a flush
    whose control word arms SB0. ``warp_filter``: the request's ``WarpFilter`` (None: every
    warp)."""
    if arch not in DRAIN_ARCHES:
        return (f"the bulk-copy rows are not assembled and measured on {arch} "
                f"(ringdrain.DRAIN_ARCHES: {', '.join(DRAIN_ARCHES)})")
    # The pool owner's three words (warp, chunk, magic) go out by USTGR. The repo's schemas:
    # sm_100a and sm_103a carry it, sm_90a and sm_120a do not (the the reported case build test's "no
    # instruction is spelled 'USTGR' on sm_90a"). Without the schema the drain cannot tell, so
    # it refuses rather than fail at assembly.
    store = uniform_store(arch)
    if store is None:
        return (f"the drain cannot check that {arch} has the USTGR instruction, the store it "
                f"uses to record which warp owns each pool slot, because {arch}'s instruction "
                f"table (sass-isa/schemas/{arch}/schema.json) is not installed")
    if store is False:
        able = [a for a in DRAIN_ARCHES if uniform_store(a)]
        return (f"{arch} has no USTGR instruction, the store the drain uses to record which "
                f"warp owns each pool slot, so the drain does not build there"
                + (f"; it is offered only on {' and '.join(able)}" if able else ""))
    if select_warp is not None:
        return ("one recorded warp per CTA shares a dummy ring with the other warps (D14.1), "
                "and a dummy ring has nothing to copy")
    if counted:
        return ("the warp filter is counted (D11), so a warp learns its record slot only at its "
                "exit, but the drain writes by global warp while the kernel runs")
    why = first_warps_refusal(warp_filter)
    if why is not None:
        return why
    if bump_first:
        return ("the ring bumps its byte count before it forms the batch's address (D14.4 "
                "bump_first), so the count runs one batch behind the stores, and the drain's "
                "tests and its exit copy read the count as the bytes written")
    if ring_bytes // DRAIN_CHUNKS < DRAIN_MIN_CHUNK_BYTES:
        return (f"a {ring_bytes} B ring gives {ring_bytes // DRAIN_CHUNKS} B chunks, under "
                f"the {DRAIN_MIN_CHUNK_BYTES} B a copy is worth; a ring of "
                f"{DRAIN_CHUNKS * DRAIN_MIN_CHUNK_BYTES} B or more per warp drains (ring_bytes), "
                f"where the shared memory leaves room for one")
    for row, text in enumerate(texts):
        op = opcode(text)
        if _is(op, OTHER_SB0_GROUP_OPS):
            return (f"row {row_ref(row)} ({op}) commits a cp.async group that DEPBAR.LE SB0 also "
                    f"counts, and its order against bulk groups is not measured")
    if sb0_rows:
        for row, text in enumerate(texts):
            m = _DEPBAR_SB0.search(text)
            if m and int(m.group(1), 0) > 0:
                return (f"row {row_ref(sb0_rows[0])} ({opcode(texts[sb0_rows[0]])}) arms SB0, and "
                        f"row {row_ref(row)} waits for SB0 to fall to {int(m.group(1), 0)}; the "
                        f"order of such events against bulk groups is not measured")
    return open_bulk_windows(texts)[1]


def _even_pair(pool: Sequence[int]) -> Optional[int]:
    return next((u for u in pool if u % 2 == 0 and (u + 1) in pool), None)


def pick_site(r_free: Sequence[int], p_free: Sequence[int]
              ) -> Tuple[Optional[DrainSite], Optional[str]]:
    """The pool registers for one tail, from the registers free there, or ``(None, why)``."""
    pair = _even_pair(r_free)
    rest = [r for r in r_free if pair is None or r not in (pair, pair + 1)]
    if pair is None or not rest:
        return None, (f"{len(r_free)} free registers at the tail"
                      f"{'' if pair is not None else ', no even pair'}; the pool take needs an "
                      f"even pair and one more")
    if not p_free:
        return None, "no free predicate at the tail for the pool take's one lane"
    return DrainSite(pair, rest[0], p_free[0]), None


def plan_ring_drain(texts: Sequence[str], tails: Sequence[Tuple[int, int]], *, arch: str,
                    ring_bytes: int, n_warps: int, ur_pool: Sequence[int],
                    up_pool: Sequence[int], waits: Mapping[int, int],
                    take_pools: Optional[Mapping[int, Tuple[Sequence[int], Sequence[int]]]] = None,
                    loops: Sequence[Sequence[int]] = (),
                    select_warp: Optional[int] = None, counted: bool = False,
                    sb0_rows: Sequence[int] = (), bump_first: bool = False,
                    warp_filter=None, desc_param: int = 0
                    ) -> Tuple[Optional[RingDrainPlan], Optional[str]]:
    """The drain for one ring, or ``(None, why)``.

    ``tails`` is ``(batch tag, row its tail is inserted before)`` for every batch; ``ur_pool``
    and ``up_pool`` are the uniform registers and predicates free from the entry row to every
    EXIT that the ring has not taken. ``waits``: tag -> the waits its batch writes
    (``batch_waits``), every tag. ``take_pools``: tag -> (registers, predicates) free at that
    tail. ``loops``: the tags of each loop's batches. The plan holds provisional sizes, one
    fixed row and no pool slots, and refuses nothing for size: the run's buffers come back in
    its one dispatch beside every launch's record and guard, and the launches are not known
    until the shards are planned, after the ring. The planner then sizes the buffers for the
    run (``size_for_run``) and copies the ring at EXIT where they do not fit
    (``planner._drain_misfit``), and the builder sizes them the same way. ``desc_param``: the
    c[0x0] offset of the memory descriptor the pool take and the exit's maximum name,
    0 when the kernel has none."""
    take_pools = take_pools or {}
    missing = sorted(t for t, _row in tails if t not in waits)
    if missing:
        raise ValueError(f"no wait count for batches {missing}")
    why = drain_refusal(texts, arch=arch, ring_bytes=ring_bytes,
                        select_warp=select_warp, counted=counted, sb0_rows=sb0_rows,
                        bump_first=bump_first, warp_filter=warp_filter)
    if why is not None:
        return None, why
    if not desc_param:
        return None, ("the kernel names no memory descriptor in c[0x0] for the pool take's "
                      "ATOMG and the exit's REDG to read (cfgfacts.kernel_desc_bank)")
    if n_warps < 1:
        return None, f"the launch has {n_warps} warps"
    # provisional: no refusal reads them, and the planner replaces them (_drain_misfit)
    sizes = DrainSizes(n_warps, ring_bytes // DRAIN_CHUNKS, fixed_slots=1, pool_slots=0,
                       readback_room=None, readback_alone=None, cliff=None)
    base = _even_pair(ur_pool)
    singles = [u for u in ur_pool if base is None or u not in (base, base + 1)][:3]
    if base is None or len(singles) < 3:
        return None, (f"the drain needs an even pair and 3 more uniform registers free to every "
                      f"EXIT ({len(ur_pool)} free"
                      f"{'' if base is not None else ', no even pair'})")
    if not up_pool:
        return None, "the drain needs one uniform predicate free to every EXIT (none free)"
    windows, _ = open_bulk_windows(texts)
    plan = RingDrainPlan(sizes=sizes, ur_dst=base, ur_slot=singles[0], ur_waits=singles[1],
                         ur_due=singles[2], up=up_pool[0], desc_param=int(desc_param))
    window_of: Dict[int, Tuple[int, int]] = {}    # a deferred tag -> the open group holding it
    for tag, row in tails:
        plan.waits[tag] = int(waits[tag])
        inside = next(((a, f) for a, f in windows if a < row <= f), None)
        if inside is not None:
            window_of[tag] = inside
            plan.deferred[tag] = (f"the drain cannot show that the kernel's own bulk group is "
                                  f"closed at the tail (rows {rows_ref(inside[0], inside[1])})")
            continue
        site, why = pick_site(*take_pools.get(tag, ((), ())))
        if site is None:
            plan.no_take[tag] = why
        else:
            plan.sites[tag] = site
    for tags in loops:
        held = sorted(t for t in tags if t in plan.deferred)
        if tags and len(held) == len(tags):
            return None, (f"the drain cannot show that the kernel's own bulk group is closed at "
                          f"any tail in the loop of batches {sorted(tags)}, so no tail there can "
                          f"copy, and the ring may overwrite chunks before any copy")
        if held:
            # Rule (d) of review round 5: a pass of the loop that skips every tail that copies
            # writes on with nothing copied, and past the ring's 4 GiB limit its byte count can
            # wrap with no sign in the head. The drain does not trace a loop's paths, so it
            # cannot show that a copying tail runs on every pass, and it refuses every loop that
            # holds a deferred tail. A batch's loop is its wait point's, so in a build this
            # refuses every deferred tail, one before the loop too (narrows it); the
            # reason therefore says only what is true wherever the tail sits (review round 6).
            a, f = window_of[held[0]]
            return None, (f"the drain cannot show that the kernel's own bulk group is closed at "
                          f"the tail of batch {held[0]} (rows {rows_ref(a, f)}), so that tail "
                          f"cannot copy a chunk, and the drain does not support such a tail yet")
        if tags and not any(t in plan.sites for t in tags):
            plan.no_pool_loops.append(sorted(tags))
    return plan, None

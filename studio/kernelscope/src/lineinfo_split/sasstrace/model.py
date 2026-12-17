"""The SASS Trace vocabulary every sasstrace module shares (docs/SASS_TRACE.md).

The buffer, one per run, is the appended kernel parameter: a zero guard (the worker places it after the
kernel's own buffers, so a write past one of their ends lands there and is reported), a 16-byte host header
(magic, first warp, warp count, log2 ring bytes), one status record per traced warp (ring_lo, buf_lo, idx,
STATUS_MAGIC), then rings aligned to their size. Host and device meet on the low 32 bits: the host reads
each ring's offset back as ``ring_lo - buf_lo``.

A vector slot holds one 16-byte record per lane {value, mask, id, cnt}, stored by one ``STG.E.128`` whose
address never reads a uniform register (stale at seven cycles on B300, E0461, against a scheduler floor of
six). A ustgr slot holds a 128-byte lane block and one uniform meta quad. A dead slot has the ustgr layout,
written by plain ``STG.E`` through registers dead at the record's row. An id of zero is an unwritten
slot; ``cnt`` counts slots from zero, so ``lost = max(0, cnt_max + 1 - slots)``. The id packs the row
(bits 0..19), the register (20..27) and the kind (28..31, never zero).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

SCHEMA = "kernelscope/sasstrace@1"
# b"STRC" little-endian
BUF_MAGIC = 0x43525453
STATUS_MAGIC = 0x50524157
BUF_VERSION = 1

HEADER_BYTES = 64
STATUS_BYTES = 16
GUARD_BYTES = 64 << 10
LANES = 32
LANE_BYTES = 16
SLOT_BYTES = LANES * LANE_BYTES
SLOT_BYTES_USTGR = 256
META_OFF_USTGR = 0xa0

# a power of two of at least 16 slots, so the ring wraps inside one aligned block and the high word holds
RING_MIN_BYTES = SLOT_BYTES * 16
RING_MAX_BYTES = 1 << 31
RING_DEFAULT_BYTES = 4 << 20
WARPS_MAX = 64
# A set of warps (the request's warps {blocks, in_block}) gives every warp of the grid its own
# 16-byte header entry (Layout.table_warps), so the grid is bounded: 16,384 warps are 256 KiB of seed.
TABLE_WARPS_MAX = 1 << 14
HEADER_ENTRY_BYTES = 16
# A set of warps by SM (warps {smids, in_block, one_block_per_sm}): the header's 16-byte entries are
# the range's header, then one a warp of a block, one an SM id and one a warp of the grid
# (Layout.sm_header). An SM id is masked to SM_ENTRIES - 1, so a load never leaves the table.
SM_WARP_ENTRIES = 32
SM_ENTRIES = 1024
SM_WARP_ENTRY0 = 1
SM_ENTRY0 = SM_WARP_ENTRY0 + SM_WARP_ENTRIES
SM_WHO_ENTRY0 = SM_ENTRY0 + SM_ENTRIES
# what an entry of an SM or a warp that is not traced adds to the ring index: past every count
SM_NOT_TRACED = 0x40000000
# How the ring a capture builds with was chosen (docs/SASS_TRACE.md §2), in the words the plan's ring.why
# carries: the request named ring_bytes ("asked"); the ring holds "N passes" of the plan's records, N from
# LOOP_FREE_PASSES or LOOP_PASSES below; or the largest ring the read-back budget holds is smaller.
RING_ASKED = "asked"
# The passes an automatic ring holds (docs/SASS_TRACE.md §2), chosen from what an unused ring costs on
# B300: next to nothing while the buffer comes back inline (16 MiB at most, deflated by the
# worker), and 2-5 s a capture past that, in a volume write and a fetch. A program that cannot loop gets
# 32 passes, never fewer than the at most 32 runs of a row its branches allow, and fewer only where 32 would
# push the buffer past INLINE_RETURN_BYTES; one that may loop gets 256, which already puts a typical loop's
# buffer at that 16 MiB.
LOOP_FREE_PASSES = 32
LOOP_PASSES = 256
RING_LARGEST = "the budget's largest"
# The largest buffer KernelBox's worker deflates and returns inline (its _INLINE_COMPRESS_TRY_BYTES); a larger
# one goes through the volume, 2-5 s a capture (mcp_exec._ask_zlib_first)
INLINE_RETURN_BYTES = 16 << 20
# KernelBox's per-blob cap (kernelbox/_run_buffers.py _MAX_DECODED_BLOB_BYTES), which a volume return of
# the trace buffer cannot pass, so no default budget asks past it
VOLUME_BLOB_MAX_BYTES = 256 << 20
# A request that names no warps traces every warp of block 0, up to this many (docs/SASS_TRACE.md §9).
WARPS_DEFAULT = 8
# The read-back budget of a capture whose request names no readback_bytes (docs/SASS_TRACE.md §2): an
# eighth of KernelBox's 1 GiB return ceiling. It gives one warp a 32 MiB ring, 65,536 vector records, which
# holds the 34,560 records of a 256-iteration loop of 135 records (new_kernel's ten-CAS block with memory
# reads), and eight warps 16,384 records each.
READBACK_DEFAULT_BYTES = 128 << 20

# never 0: an all-zero meta quad is an unwritten slot
KIND_R = 1        # a 32-bit general register (reg = its index)
KIND_P = 2        # a per-lane predicate: the VOTE.ANY ballot (reg = P index)
KIND_UR = 3       # a uniform register (reg = UR index)
KIND_UP = 4       # a uniform predicate (meta only in v1)
KIND_NOTE = 5     # a row whose value is not captured (meta only; a note says why)
# an async row's destination register, captured at its paired wait (``Slot.at``, §3a)
KIND_AR = 6
# A register the row READS, captured BEFORE the row runs (docs/SASS_TRACE.md §3b): a 32-bit general
# register, a per-lane predicate (its ballot) and a uniform register. Their own kinds, so a reader never
# takes a value before a row for a value after it.
KIND_IN_R = 7
KIND_IN_P = 8
KIND_IN_UR = 9
# A TMA row's tensor map, read BEFORE the row like a register it reads (docs/SASS_TRACE.md §3d): lane l holds
# the map's word l, for the words that hold a field (tensormap.words_read); reg is the map's address UR.
KIND_MAP = 10
READ_KINDS = frozenset({KIND_IN_R, KIND_IN_P, KIND_IN_UR, KIND_MAP})
KIND_NAMES = {KIND_R: "R", KIND_P: "P", KIND_UR: "UR", KIND_UP: "UP", KIND_NOTE: "note", KIND_AR: "AR",
              KIND_IN_R: "inR", KIND_IN_P: "inP", KIND_IN_UR: "inUR", KIND_MAP: "map"}
# the register class a read kind names, and the read kind of a class
READ_CLASS = {KIND_IN_R: "R", KIND_IN_P: "P", KIND_IN_UR: "UR"}

# Which registers a recorded row's read records hold (docs/SASS_TRACE.md §3b): "memory" (the default)
# records a memory row's address and data registers, "all" every source R, P and UR of every recorded row,
# "none" no read at all (the trace before reads existed).
READS_MEMORY = "memory"
READS_ALL = "all"
READS_NONE = "none"
READS = (READS_MEMORY, READS_ALL, READS_NONE)
READS_DEFAULT = READS_MEMORY
# The address log's reads (§3f), never a request's `reads`: a memory row's address registers only (a TMA row's
# map pair and coordinates), with no store data and no destination write.
READS_ADDRESS = "address"

# Which records a full ring keeps (docs/SASS_TRACE.md §2): "newest" rolls over the oldest; "first" keeps the
# first records in all but the ring's last slot, which takes every later record, so the decoder counts what
# was dropped from the newest one's counter. A checked capture keeps the start of the run, a crash capture
# the rows before the fault.
KEEP_FIRST = "first"
KEEP_NEWEST = "newest"
KEEPS = (KEEP_FIRST, KEEP_NEWEST)
KEEP_DEFAULT = {"checked": KEEP_FIRST, "crash": KEEP_NEWEST}

ID_ROW_BITS = 20
ID_REG_SHIFT = 20
ID_KIND_SHIFT = 28
ROWS_MAX = 1 << ID_ROW_BITS

PROFILE_VECTOR = "vector"
PROFILE_USTGR = "ustgr"
# no fresh register: each record's scratch is dead at its row (sasstrace/sites.py)
PROFILE_DEAD = "dead"
PROFILES = (PROFILE_VECTOR, PROFILE_USTGR, PROFILE_DEAD)
PROFILE_AUTO = "auto"
# The arches the dead profile is built for: its STG.E [R.64+imm] meta stores pass the edit lane's oracle gate
# on each (sm_103a included, 2026-10-22: k_ldg and k_wide built with every gate green). sm_8x global ops
# read a descriptor their text hides, and nothing else is built yet.
DEAD_ARCHES = ("sm_100a", "sm_103a", "sm_120a")
DEAD_ARCHES_WORDS = "sm_100a, sm_103a and sm_120a"
# profiles whose kit holds the meta in a uniform quad {mask, id, cnt, -}, which the USTGR stores read. The dead
# profile writes the same slot meta through a dead register (MOV Rx, id), so its kit keeps vector's {mask, cnt}
# pair and takes 7 uniform registers, not 9
QUAD_META_PROFILES = (PROFILE_USTGR,)


def slot_bytes(profile: str) -> int:
    return SLOT_BYTES if profile == PROFILE_VECTOR else SLOT_BYTES_USTGR

REFUSALS = (
    "sasstrace_arch",              # not a Blackwell arch (the measured laws)
    "sasstrace_cfg_unresolved",    # an unresolved / indirect control transfer
    "sasstrace_call",              # CALL / RET: the copy cannot carry a callee
    "sasstrace_unsupported_row",   # a PC-dependent or register-mode row
    "sasstrace_relocation",        # relocations inside the function text
    "sasstrace_rows_cap",          # more rows than the id can name
    "sasstrace_live_in",           # a register is live into row 0
    "sasstrace_regcount",          # the fresh registers do not fit 255
    "sasstrace_ur_budget",         # not enough never-named uniform registers
    "sasstrace_no_budget",         # buffer / readback budget
    "sasstrace_form",              # the arch's schema lacks a needed form
    "sasstrace_selection",         # the request names what the kernel lacks
    "sasstrace_sched_verify",      # the edit lane / scheduler refused
    "sasstrace_identity_gate",     # original rows changed, or the copy differs
    "sasstrace_control_law",       # an inserted row breaks a pinned law
    "sasstrace_param_append_unsupported",
    "sasstrace_run_failed",
    "sasstrace_crash_unsupported",  # crash mode: the server cannot read a failed launch
    "one_block_per_sm_broken",     # a set by SM: an SM ran several traced blocks (the CUDA trace's code)
    "sasstrace_launch_mismatch",
    "sasstrace_decode",            # the read-back buffer is not what the build wrote
    "sasstrace_engine",            # another reused ktime stage refused (message says why)
    "sasstrace_dead_registers",    # the dead profile: no recorded row has the dead registers a record needs
    "sasstrace_dead_gate",         # the dead profile: a record's scratch is live after its rows (applied)
)


class SasstraceError(Exception):
    """Named refusal. ``code`` is one of REFUSALS; the message names the fix."""

    def __init__(self, code: str, message: str, detail: Optional[dict] = None):
        assert code in REFUSALS, code
        super().__init__(message)
        self.code = code
        self.detail = detail or {}


def pack_id(row: int, reg: int, kind: int) -> int:
    if not 0 <= row < ROWS_MAX:
        raise SasstraceError(
            "sasstrace_rows_cap",
            f"row {row} does not fit the id's {ID_ROW_BITS}-bit row field (at most {ROWS_MAX} rows)")
    if not 0 <= reg < 256:
        raise ValueError(f"reg {reg} outside 0..255")
    if not 1 <= kind < 16:
        raise ValueError(f"kind {kind} outside 1..15")
    return row | (reg << ID_REG_SHIFT) | (kind << ID_KIND_SHIFT)


def unpack_id(value: int) -> Tuple[int, int, int]:
    """-> ``(row, reg, kind)``."""
    value = int(value) & 0xffffffff
    return (value & (ROWS_MAX - 1), (value >> ID_REG_SHIFT) & 0xff, (value >> ID_KIND_SHIFT) & 0xf)


def validate_ring_bytes(v) -> int:
    if v is None:
        return RING_DEFAULT_BYTES
    if isinstance(v, bool) or not isinstance(v, int):
        raise SasstraceError("sasstrace_selection", f"ring_bytes must be an int, got {v!r}")
    if v & (v - 1) or not RING_MIN_BYTES <= v <= RING_MAX_BYTES:
        raise SasstraceError(
            "sasstrace_selection",
            f"ring_bytes {v} must be a power of two from {RING_MIN_BYTES} "
            f"to {RING_MAX_BYTES} (the wrap is one mask)")
    return v


def validate_warps(first, count) -> Tuple[int, int]:
    """The contiguous range of global warp indices one capture traces."""
    if first is None:
        first = 0
    if count is None:
        count = 1
    for name, v in (("first", first), ("count", count)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SasstraceError("sasstrace_selection", f"warps.{name} must be a non-negative int, got {v!r}")
    if not 1 <= count <= WARPS_MAX:
        raise SasstraceError("sasstrace_selection", f"warps.count {count} must be 1..{WARPS_MAX}")
    return int(first), int(count)


# docs/SASS_TRACE.md §9: after each recorded row's stores, what nvcc 13.4 emits for __threadfence() or
# __threadfence_system(). Only a sequentially consistent fence orders a store before a later load, and its
# ERRBAR stops a warp after a faulting store. It also orders the kernel's own traffic, so it is opt-in.
FENCE_NONE = "none"
FENCES = (FENCE_NONE, "gpu", "sys")
FENCE_ROWS = {"gpu": ("MEMBAR.SC.GPU", "ERRBAR", "CGAERRBAR", "CCTL.IVALL"),
              "sys": ("MEMBAR.SC.SYS", "ERRBAR", "CGAERRBAR", "CCTL.IVALL")}


def validate_fence(v) -> str:
    if v is None:
        return FENCE_NONE
    if v not in FENCES:
        raise SasstraceError("sasstrace_selection", f"fence must be one of {', '.join(FENCES)}, got {v!r}")
    return str(v)


def validate_profile(v) -> str:
    if v is None:
        return PROFILE_AUTO
    if v not in PROFILES and v != PROFILE_AUTO:
        raise SasstraceError("sasstrace_selection", f"profile must be one of {PROFILES} or 'auto', got {v!r}")
    return str(v)


def validate_keep(v, capture_mode: str = "checked") -> str:
    """``keep`` -> one of KEEPS; None is the capture mode's default (KEEP_DEFAULT)."""
    if v is None:
        return KEEP_DEFAULT.get(capture_mode, KEEP_NEWEST)
    if v not in KEEPS:
        raise SasstraceError(
            "sasstrace_selection",
            f"keep must be one of {', '.join(KEEPS)}, got {v!r}: first stops filling a warp's ring when it "
            "is full and counts what it dropped, newest rolls over the oldest records")
    return str(v)


def validate_reads(v) -> str:
    """``reads`` -> one of READS; None is the default, "memory"."""
    if v is None:
        return READS_DEFAULT
    if v not in READS:
        raise SasstraceError(
            "sasstrace_selection",
            f"reads must be one of {', '.join(READS)}, got {v!r}: memory records a memory row's address "
            "and data registers before it runs, all every source register of every recorded row, none no "
            "read")
    return str(v)


def form_terms(form: dict) -> List[List[str]]:
    """An address form's summands (slots.address_form): its ``terms``, else a wide form's regs as one pair
    and a window form's each alone, as every document written before ``terms`` spells them."""
    if form.get("terms") is not None:
        return form["terms"]
    regs = form.get("regs") or []
    return [regs] if form.get("wide") else [[n] for n in regs]


@dataclass(frozen=True)
class Layout:
    """The buffer of one run: how many warps, how big a ring each."""
    ring_bytes: int
    n_warps: int
    profile: str = PROFILE_VECTOR
    header_bytes: int = HEADER_BYTES
    status_bytes: int = STATUS_BYTES
    guard_bytes: int = GUARD_BYTES
    keep: str = KEEP_NEWEST
    # A set of warps instead of a range. ``table_warps`` is the grid's warp count, which the build
    # bakes: the header then holds one 16-byte entry a grid warp (the prologue loads its own), and
    # ``header_bytes`` grows to hold them. ``warp_ids`` are the traced warps' global indices in
    # ring order, which only a run and a decode know; a range (table_warps 0) has none.
    table_warps: int = 0
    warp_ids: Optional[Tuple[int, ...]] = None
    # A set by SM, which the run resolves: the header holds an entry a warp of a block, a chosen
    # SM and a grid warp (``sm_header``). ``sm_set`` is ``(smids, in_block)`` of a run; the ring of
    # SM rank r's warp j is ``r * len(in_block) + j``. ``warp_ids`` are known only once the run's
    # buffer says which block ran on each SM (``sm_resolved``), None for a ring no block took.
    sm_table: bool = False
    sm_set: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
    # An address map (addrmap.AddrMap, docs/SASS_TRACE.md §3e): every warp of the grid runs the copy, which
    # keeps no ring; the map's region of this many bytes sits between the header and the status records,
    # so its offsets, which the copy's rows carry, do not depend on the warp count.
    addrmap_bytes: int = 0

    def __post_init__(self):
        entries = self.table_warps + (SM_WHO_ENTRY0 if self.sm_table else 0)
        if entries:
            need = -(-entries * HEADER_ENTRY_BYTES // HEADER_BYTES) * HEADER_BYTES
            object.__setattr__(self, "header_bytes", max(HEADER_BYTES, need))

    def warp_of(self, idx: int, first_warp: int) -> int:
        """The global index of the warp that owns ring ``idx``."""
        return first_warp + idx if self.warp_ids is None else self.warp_ids[idx]

    @property
    def traced_rings(self) -> list:
        """The rings a decode reads: all of them, but for a set by SM those a block took."""
        return [i for i in range(self.n_warps) if self.warp_ids is None or self.warp_ids[i] is not None]

    @property
    def slot_bytes(self) -> int:
        return slot_bytes(self.profile)

    @property
    def slots(self) -> int:
        return self.ring_bytes // self.slot_bytes

    @property
    def kept(self) -> int:
        """The records a warp's ring keeps: every slot when it rolls over, all but the last when it keeps
        the first records (the last slot takes every later one, to count them)."""
        return self.slots - 1 if self.keep == KEEP_FIRST else self.slots

    @property
    def header_off(self) -> int:
        return self.guard_bytes

    @property
    def addrmap_off(self) -> int:
        """Where an address map's region starts (the header's end; 64-byte aligned like the header)."""
        return self.guard_bytes + self.header_bytes

    @property
    def status_off(self) -> int:
        return self.guard_bytes + self.header_bytes + self.addrmap_bytes

    @property
    def rings_off_min(self) -> int:
        return self.status_off + self.status_bytes * self.n_warps

    @property
    def buf_bytes(self) -> int:
        """The bytes the host allocates: one ring of slack for ring 0's device-side alignment; an address
        map's run keeps no ring."""
        if self.addrmap_bytes:
            return self.rings_off_min
        return self.rings_off_min + self.ring_bytes * (self.n_warps + 1)

    def header(self, first_warp: int) -> bytes:
        """The header the host writes at ``header_off``: 16 bytes for a range, {magic, first warp,
        count, log2 ring}. The prologue traces a warp when ``its index - first < count``, and that
        difference is its ring. For a set the header is that entry once a grid warp: a traced warp's
        names ``first`` as its index less its ring, so the same test yields its ring, and the rest
        hold a zero count, which no difference is under."""
        import struct
        log2 = self.ring_bytes.bit_length() - 1
        if self.sm_table:
            return self.sm_header()
        if not self.table_warps:
            return struct.pack("<IIII", BUF_MAGIC, first_warp, self.n_warps, log2)
        out = bytearray(struct.pack("<IIII", BUF_MAGIC, 0, 0, log2) * self.table_warps)
        for ring, warp in enumerate(self.warp_ids):
            struct.pack_into("<IIII", out, warp * HEADER_ENTRY_BYTES,
                             BUF_MAGIC, warp - ring, self.n_warps, log2)
        return bytes(out)

    def header_entry_off(self, first_warp: int) -> int:
        """Where the first traced warp's header entry sits: the header itself for a range, and
        for a set by SM, whose first entry is a range's header with first 0."""
        by_warp = self.table_warps and not self.sm_table
        return self.header_off + (first_warp * HEADER_ENTRY_BYTES if by_warp else 0)

    def sm_header(self) -> bytes:
        """A set by SM's header: 16-byte entries the prologue indexes. Entry 0 is the range's
        header ``{magic, 0, count, log2 ring}``. Then word 0 of an entry a warp of a block: its
        rank among ``in_block``, or SM_NOT_TRACED. Then of an entry an SM id: its rank among the
        chosen SMs times the warps traced in a block, or SM_NOT_TRACED. The prologue adds the two
        and traces the warp when the sum is under the count, so the sum is its ring. The last
        entries, one a warp of the grid, are zero: every warp stores its SM id + 1 in its own
        (``sm_resolved`` reads them)."""
        import struct
        smids, in_block = self.sm_set
        out = bytearray(SM_WHO_ENTRY0 * HEADER_ENTRY_BYTES)
        struct.pack_into("<IIII", out, 0, BUF_MAGIC, 0, self.n_warps, self.ring_bytes.bit_length() - 1)
        for w in range(SM_WARP_ENTRIES):
            rank = in_block.index(w) if w in in_block else SM_NOT_TRACED
            struct.pack_into("<I", out, (SM_WARP_ENTRY0 + w) * HEADER_ENTRY_BYTES, rank)
        for s in range(SM_ENTRIES):
            base = smids.index(s) * len(in_block) if s in smids else SM_NOT_TRACED
            struct.pack_into("<I", out, (SM_ENTRY0 + s) * HEADER_ENTRY_BYTES, base)
        return bytes(out)

    def sm_resolved(self, raw: bytes, warps_per_block: int) -> Tuple["Layout", list]:
        """What a set by SM's run wrote -> ``(the layout with its warp_ids, sms)``: every warp of
        the grid stored its SM id + 1, so each chosen SM's blocks are the blocks whose traced
        warps name it. ``sms`` is ``[{"smid", "blocks"}]``, a block list of two or more being a
        broken one-block-per-SM assumption, whose rings hold several blocks' records; the ids of
        such an SM and of one no block ran on are None."""
        import struct
        smids, in_block = self.sm_set
        base = self.header_off + SM_WHO_ENTRY0 * HEADER_ENTRY_BYTES
        on_sm: dict = {}
        for warp in range(self.table_warps):
            (who,) = struct.unpack_from("<I", raw, base + warp * HEADER_ENTRY_BYTES)
            block, in_b = divmod(warp, warps_per_block)
            if who and in_b in in_block:
                on_sm.setdefault(who - 1, set()).add(block)
        sms, ids = [], []
        for smid in smids:
            blocks = sorted(on_sm.get(smid, ()))
            sms.append({"smid": smid, "blocks": blocks})
            ids += [blocks[0] * warps_per_block + w if len(blocks) == 1 else None for w in in_block]
        from dataclasses import replace
        return replace(self, warp_ids=tuple(ids)), sms

    def seed(self, first_warp: int) -> bytes:
        """The buffer's initial bytes (the worker zeroes the rest)."""
        return bytes(self.guard_bytes) + self.header(first_warp)

    @classmethod
    def of_document(cls, doc: dict) -> "Layout":
        """The layout a stored ``sasstrace@1`` document was captured with (pre-guard captures: offset 0)."""
        ring = doc["ring"]
        return cls(ring_bytes=int(ring["bytes"]), n_warps=int(doc["warps"]["count"]),
                   profile=doc.get("profile") or PROFILE_VECTOR,
                   guard_bytes=int(ring.get("guard_bytes", 0)),
                   keep=ring.get("keep") or KEEP_NEWEST,
                   table_warps=int(ring.get("table_warps", 0)),
                   warp_ids=tuple(doc["warps"]["ids"]) if doc["warps"].get("ids") else None,
                   sm_table=bool(ring.get("sm_table")),
                   sm_set=((tuple(doc["warps"]["smids"]), tuple(doc["warps"]["in_block"]))
                           if ring.get("sm_table") else None),
                   addrmap_bytes=int(ring.get("addrmap_bytes", 0)))


@dataclass
class Slot:
    """One record the copy of ``row`` writes. ``at`` places an async destination elsewhere: ``(wait row,
    "after")`` after the warpgroup wait's copy, ``(wait row, "before")`` before a row whose control word
    waits on the async scoreboard. The id still names ``row``."""
    row: int
    kind: int
    reg: int = 0
    note: str = ""
    at: Optional[Tuple[int, str]] = None

    @property
    def placed(self) -> int:
        return self.row if self.at is None else self.at[0]

    @property
    def id(self) -> int:
        return pack_id(self.row, self.reg, self.kind)

    @property
    def name(self) -> str:
        k = KIND_NAMES.get(self.kind, "?")
        if self.kind in (KIND_R, KIND_UR):
            return f"{k}{self.reg}"
        if self.kind == KIND_AR:
            return f"R{self.reg}"
        if self.kind == KIND_P:
            return f"P{self.reg}"
        if self.kind == KIND_UP:
            return f"UP{self.reg}"
        if self.kind == KIND_MAP:
            return "map"
        if self.kind in READ_KINDS:
            return f"{READ_CLASS[self.kind]}{self.reg}"
        return k

    @property
    def is_read(self) -> bool:
        """A source register or a TMA row's map, recorded before its row runs (§3b, §3d)."""
        return self.kind in READ_KINDS


@dataclass
class Guard:
    """A row's guard predicate as the record's vote must read it."""
    kind: str            # "none", "P", "UP", "never" (@!PT)
    index: int = 0
    negated: bool = False


@dataclass
class Kit:
    """The kit owns fresh R registers above the kernel's ceiling and URs no user row names.
    Only the prologue may borrow URs the kernel writes before reading.
    The dead profile owns no R at all (``fresh_r`` is empty), since
    each record writes registers dead at its row. ``ur_meta`` is the mask then the counter (a quad {mask, id, cnt,
    -} for ustgr, whose stores read the id from a uniform register) and holds the buffer pointer during the
    prologue. The vector profile votes its mask into the quad instead (emit._vote_rows says why), so its copy
    writes only the counter there.

    On sm_80/86/87/89 a global memory op reads a UR pair its text does not print as its memory
    descriptor, so ``ur_desc`` (an even pair) holds the kernel's own, loaded in the prologue from
    ``c[0x0][mem_desc]``, and every global op of the kit names ``desc[UR{ur_desc}]``. None elsewhere.
    On sm_90a and later ``mem_desc`` is set only for a kernel with TMA map records, which load the
    descriptor into the address pair for their reads of the map (emit._map_rows).

    The held kit (vector only, where the kernel leaves too few URs unnamed for the whole set) holds one UR
    across the copy, ``ur_count``, the record count, which no kernel row names, and its copy writes no
    other UR. A UR is the whole warp's, so a path the warp diverged onto may hold a value in any UR the
    kernel names, and no per-path liveness shows one dead for the warp. The prologue runs before the warp
    can diverge and borrows the rest of the kit from the URs dead on entry (all of them in
    ``prologue_only``). In the copy R{r_lane} holds the ring base plus the lane's offset, and each record
    forms its slot's address in R{r_addr} from the count (the slot arithmetic in R{r_tmp}) and its mask in
    R{r_quad + 1}. A uniform guard reaches the vote through P0, which R{r_quad + 2} saves and gives back, as
    the full kit's vote does, and no tensor map is read. The count is uniform, so records on divergent paths
    take distinct slots, as they do with the full kit."""
    profile: str
    r_lane: Optional[int]
    ur_addr: int
    ur_meta: int
    ur_t: int
    ur_base_lo: int
    ur_n: int = 0
    r_quad: Optional[int] = None
    r_addr: Optional[int] = None
    r_tmp: Optional[int] = None
    sb: int = 0
    sb_u: int = 5
    declared_regcount: int = 0
    base_regcount: int = 0
    # the descriptor pair (sm_80/86/87/89 only) and the descriptor's c[0x0] offset (also for map records)
    ur_desc: Optional[int] = None
    mem_desc: Optional[int] = None
    # The URs the prologue borrows dead on entry and gives back before either path enters user code: a subset
    # of ur_t and ur_n for the full kit, all seven of its setup URs for the held kit.
    prologue_only: Tuple[int, ...] = ()
    # the held kit's one UR held across the copy, the record count (None: the full kit)
    ur_count: Optional[int] = None

    @property
    def held(self) -> bool:
        return self.ur_count is not None

    @property
    def ur_mask(self) -> int:
        return self.ur_meta

    @property
    def ur_cnt(self) -> int:
        if self.ur_count is not None:
            return self.ur_count
        return self.ur_meta + (2 if self.profile in QUAD_META_PROFILES else 1)

    @property
    def ur_id(self) -> Optional[int]:
        return self.ur_meta + 1 if self.profile in QUAD_META_PROFILES else None

    @property
    def ur_zero(self) -> Optional[int]:
        return self.ur_meta + 3 if self.profile in QUAD_META_PROFILES else None

    @property
    def fresh_r(self) -> List[int]:
        out = [] if self.r_lane is None else [self.r_lane]
        if self.r_tmp is not None:
            out.append(self.r_tmp)
        if self.r_quad is not None:
            out += [self.r_quad + i for i in range(4)]
        if self.r_addr is not None:
            out += [self.r_addr, self.r_addr + 1]
        return sorted(out)

    @property
    def urs(self) -> List[int]:
        n_meta = 4 if self.profile in QUAD_META_PROFILES else 2
        desc = [] if self.ur_desc is None else [self.ur_desc, self.ur_desc + 1]
        held = [] if self.ur_count is None else [self.ur_count]
        return sorted([self.ur_addr, self.ur_addr + 1, self.ur_t,
                       self.ur_base_lo, self.ur_n]
                      + [self.ur_meta + i for i in range(n_meta)] + desc + held)

    def record(self) -> dict:
        return {"profile": self.profile, "r_lane": self.r_lane,
                "r_tmp": self.r_tmp, "r_quad": self.r_quad, "r_addr": self.r_addr,
                "ur_addr": self.ur_addr, "ur_meta": self.ur_meta,
                "ur_t": self.ur_t, "ur_base_lo": self.ur_base_lo,
                "ur_n": self.ur_n, "sb": self.sb, "sb_u": self.sb_u,
                **({"prologue_only": list(self.prologue_only)} if self.prologue_only else {}),
                **({"ur_count": self.ur_count} if self.ur_count is not None else {}),
                **({"ur_desc": self.ur_desc, "mem_desc": self.mem_desc}
                   if self.ur_desc is not None else {}),
                "regcount": {"base": self.base_regcount,
                             "declared": self.declared_regcount}}


@dataclass
class Row:
    """One emitted row: its text, its control (None: the scheduler fills it), the text nvdisasm prints when
    it differs (the identity gate's ledger), and an optional label."""
    sass: str
    control: Optional[dict] = None
    ledger: Optional[str] = None
    label: Optional[str] = None
    attrs: Optional[str] = None
    # the control is only a stall floor: the scheduler still adds waits, and the gate checks stall >= N
    floor: bool = False
    # names desc[URk] on sm_80/sm_89 and ships ptxas's word for it (recipe insert ptxas_desc); the ledger
    # is the row without desc[URk], as nvdisasm prints that word
    ptxas_desc: bool = False

    @property
    def declared(self) -> str:
        return self.ledger if self.ledger is not None else self.sass

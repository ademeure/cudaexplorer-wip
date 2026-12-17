"""Raw SASS Trace buffer -> per-warp records, refusing (``sasstrace_decode``) rather than reading a wrong
ring as data: the header must echo the request, each status record its own index, and every record's
``cnt`` its slot; a vector slot's lanes must agree on id and mask.

A vector slot's record is the one with the newest ``cnt`` among its lanes; an older lane was inactive and
reads as not stored. A ustgr slot's one meta quad cannot tell an active guard-false lane from an inactive
one, so ``stored`` is the mask. ``partial=True`` reads a buffer the kernel did not finish writing (crash
mode): records in flight are named missing instead of refused.

The ring loop and the guard scan run in libtracedec (native/tracedec, through _native.py) unless
SASSTRACE_NATIVE says otherwise. Their Python twins stay as the legacy path (LEGACY), and they are
the code from before the native path, unchanged, so the shadow modes compare the native path with it. The native
path words its refusals and notes through the formatters here, in main's words, and both decoders return
plain lists of Record.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple

from . import _native
from .model import (BUF_MAGIC, KEEP_FIRST, KEEP_NEWEST, KIND_NAMES, LANES, LANE_BYTES, META_OFF_USTGR,
                    PROFILE_VECTOR, STATUS_MAGIC, Layout, SasstraceError, unpack_id)

__all__ = ["Record", "WarpTrace", "Decoded", "decode_buffer"]


@dataclass
class Record:
    seq: int            # the slot counter, from 0
    row: int            # the original row
    reg: int
    kind: int
    mask: int           # executed lanes (the vote under the row's guard)
    stored: int         # lanes that wrote this record (the active lanes)
    lanes: List[int]    # 32 raw words, meaningless where not stored
    slot: int = 0       # the ring slot it was read from

    @property
    def kind_name(self) -> str:
        return KIND_NAMES.get(self.kind, "?")

    def value(self, lane: int) -> Optional[int]:
        """The lane's word when it stored the record and executed the row, else None."""
        bit = 1 << lane
        return self.lanes[lane] if (self.stored & bit and self.mask & bit) else None

    def to_dict(self) -> dict:
        return {"seq": self.seq, "row": self.row, "reg": self.reg,
                "kind": self.kind_name, "mask": self.mask, "stored": self.stored,
                "lanes": list(self.lanes)}


# libtracedec's PackedRecord (native/tracedec/src/abi.rs): seq, row, reg, kind, mask, stored, slot, 32 lanes
_PACKED = struct.Struct("<7I32I")


def _packed_records(buf: bytes) -> List[Record]:
    """libtracedec's packed records as the list of Record the Python decoder returns."""
    rec = Record
    return [rec(t[0], t[1], t[2], t[3], t[4], t[5], list(t[7:]), t[6])
            for t in _PACKED.iter_unpack(buf)]


@dataclass
class WarpTrace:
    warp: int           # global warp index
    idx: int            # its index in the traced range
    seen: bool          # the prologue wrote the status record
    ring_off: int       # the ring's byte offset in the buffer
    records: List[Record] = field(default_factory=list)
    total: int = 0  # records written in all
    # records not kept: the oldest, overwritten (keep "newest"), or the later ones, dropped (keep "first")
    lost: int = 0
    missing: List[int] = field(default_factory=list)  # partial reads: seqs no slot holds
    notes: List[str] = field(default_factory=list)
    # keep "first": the newest record, from the ring's last slot, which counts the dropped ones; it is no
    # record of the kept run (the records between are gone), so it names where the warp got to
    tail: Optional[Record] = None

    @property
    def wrapped(self) -> bool:
        return self.lost > 0


@dataclass
class Decoded:
    first_warp: int
    n_warps: int
    ring_bytes: int
    warps: List[WarpTrace]
    guard: Optional[dict] = None
    keep: str = KEEP_NEWEST

    def by_warp(self) -> Dict[int, WarpTrace]:
        return {w.warp: w for w in self.warps}


# ---- the native decoder's words, which are main's ----------------------------------------------------

# the decode refusals by code, as libtracedec reports them (native/tracedec/src/abi.rs ERR_*)
ERR_STATUS_IDX, ERR_RING0_ALIGN, ERR_RING_OFFSET, ERR_RING_PAST_END = 2, 3, 4, 5
ERR_LANE_DISAGREE, ERR_SLOT_MAP, ERR_NOT_CONTIGUOUS = 6, 7, 8


def _decode_refusal(code: int, layout: Layout, n_raw: int, *, warp: int = 0, slot: int = 0, seq: int = 0,
                    a: int = 0, b: int = 0, list_a=(), list_b=()) -> SasstraceError:
    """The ``sasstrace_decode`` refusal ``code`` in the Python decoder's words, from the numbers libtracedec
    reports: ``warp`` the ring, ``slot`` and ``seq`` the slot and record, ``a`` and ``b`` as each code says
    below, and ``list_a`` and ``list_b`` the ids and masks (at most 4) or the missing and extra seqs (at
    most 6)."""
    first = layout.keep == KEEP_FIRST
    ring = layout.ring_bytes
    if code == ERR_STATUS_IDX:          # a: the index the status record names
        why = (f"status record {warp} names warp index {a}: the prologue's "
               f"warp arithmetic disagrees with the host's")
    elif code == ERR_RING0_ALIGN:       # a: ring 0's offset
        why = (f"ring 0 sits at buffer offset {a}, outside the alignment "
               f"window [{layout.rings_off_min}, {layout.rings_off_min + ring})")
    elif code == ERR_RING_OFFSET:       # a: the warp's ring offset, b: ring 0's plus the warp's rings
        why = f"warp {warp}'s ring offset {a} is not ring 0's + {warp} rings ({b})"
    elif code == ERR_RING_PAST_END:     # a: the warp's ring offset
        why = f"warp {warp}'s ring at {a} runs past the buffer ({n_raw})"
    elif code == ERR_LANE_DISAGREE:
        why = (f"warp {warp} slot {slot}: the lanes of record {seq} do not "
               f"agree (ids {list(list_a)}, masks {list(list_b)})")
    elif code == ERR_SLOT_MAP:
        why = (f"warp {warp} slot {slot}: record seq {seq} maps to slot "
               f"{min(seq, layout.slots - 1) if first else seq % layout.slots} "
               f"(the {'stop' if first else 'wrap'} arithmetic disagrees)")
    elif code == ERR_NOT_CONTIGUOUS:    # a, b: the range a..b-1 the records should be
        why = (f"warp {warp}: the ring's records are not the contiguous range "
               f"{a}..{b - 1} (missing {list(list_a)}, extra {list(list_b)})")
    else:
        raise RuntimeError(f"libtracedec: unknown decode refusal code {code}")
    return SasstraceError("sasstrace_decode", why)


NOTE_NO_STATUS = ("no status record: the warp never took the "
                  "traced path (not launched, or the launch has fewer warps)")
NOTE_NEAR_LIMIT = ("count_near_limit: the slot counter passed "
                   "2^31; a wrap at 2^32 would hide records")


def _note_bad_tag(tag: int) -> str:
    return (f"status record carries tag {tag:#x}, not "
            f"{STATUS_MAGIC:#x}: the warp's prologue did not write it")


def _note_missing(missing: List[int]) -> str:
    return (f"{len(missing)} record(s) missing ({_spans(missing)}): they were in flight "
            "when the kernel stopped, or still landing when a live read copied the ring")


def _spans(seqs: List[int]) -> str:
    """``[3, 4, 5, 9]`` -> ``"3..5, 9"``."""
    out, i = [], 0
    while i < len(seqs):
        j = i
        while j + 1 < len(seqs) and seqs[j + 1] == seqs[j] + 1:
            j += 1
        out.append(str(seqs[i]) if i == j else f"{seqs[i]}..{seqs[j]}")
        i = j + 1
    return ", ".join(out[:6]) + (", ..." if len(out) > 6 else "")


# ---- the Python ring decoder (LEGACY) ---------------------------------------------------------

_ZERO_VECTOR_SLOT = bytes(LANES * LANE_BYTES)   # LEGACY
_VECTOR_WORDS = struct.Struct(f"<{LANES * 4}I")  # LEGACY


def _mapped(newest: int, slot: int, slots: int, first: bool, sink: bool) -> bool:
    """Whether a record's count belongs in its slot: ``cnt mod slots`` while the ring rolls over; under
    keep "first" a data slot holds the record of its own count and the last slot (``sink``) every count
    from its own on."""
    # LEGACY: main's code, which native/tracedec/src/sasstrace.rs mapped ports; change both together.
    if sink:
        return newest >= slot
    return newest == slot if first else newest % slots == slot


def _slot_vector(raw: bytes, base: int, slot: int, slots: int, warp_i: int,
                 first: bool = False, sink: bool = False):
    """One vector slot's newest record, or None when no lane ever wrote it."""
    # LEGACY: main's code, which sasstrace.rs decode_slot_vector ports; change both together.
    if raw[base:base + len(_ZERO_VECTOR_SLOT)] == _ZERO_VECTOR_SLOT:
        return None                     # never written: the worker zeroes the buffer
    words = _VECTOR_WORDS.unpack_from(raw, base)
    per_lane = [words[4 * l:4 * l + 4] for l in range(LANES)]
    written = [(l, r) for l, r in enumerate(per_lane) if r[2] != 0]
    if not written:
        return None
    newest = max(r[3] for _l, r in written)
    stored, mask_set, id_set, lanes = 0, set(), set(), [0] * LANES
    for l, (value, mask, rid, cnt) in enumerate(per_lane):
        lanes[l] = value
        if rid != 0 and cnt == newest:
            stored |= 1 << l
            mask_set.add(mask)
            id_set.add(rid)
    if len(id_set) != 1 or len(mask_set) != 1:
        raise SasstraceError(
            "sasstrace_decode",
            f"warp {warp_i} slot {slot}: the lanes of record {newest} do not "
            f"agree (ids {sorted(id_set)[:4]}, masks {sorted(mask_set)[:4]})")
    if not _mapped(newest, slot, slots, first, sink):
        raise SasstraceError(
            "sasstrace_decode",
            f"warp {warp_i} slot {slot}: record seq {newest} maps to slot "
            f"{min(newest, slots - 1) if first else newest % slots} "
            f"(the {'stop' if first else 'wrap'} arithmetic disagrees)")
    rid = id_set.pop()
    row, reg, kind = unpack_id(rid)
    return Record(seq=newest, row=row, reg=reg, kind=kind, mask=mask_set.pop(),
                  stored=stored, lanes=lanes, slot=slot)


def _slot_ustgr(raw: bytes, base: int, slot: int, slots: int, warp_i: int,
                first: bool = False, sink: bool = False):
    # LEGACY: main's code, which sasstrace.rs decode_slot_ustgr ports; change both together.
    mask, rid, cnt, _tag = struct.unpack_from("<IIII", raw, base + META_OFF_USTGR)
    if rid == 0:
        return None
    if not _mapped(cnt, slot, slots, first, sink):
        raise SasstraceError(
            "sasstrace_decode",
            f"warp {warp_i} slot {slot}: record seq {cnt} maps to slot "
            f"{min(cnt, slots - 1) if first else cnt % slots} "
            f"(the {'stop' if first else 'wrap'} arithmetic disagrees)")
    row, reg, kind = unpack_id(rid)
    lanes = list(struct.unpack_from(f"<{LANES}I", raw, base))
    return Record(seq=cnt, row=row, reg=reg, kind=kind, mask=mask, stored=mask, lanes=lanes, slot=slot)


def _decode_rings_py(raw: bytes, layout: Layout, *, first_warp: int,
                     profile: str, partial: bool = False) -> List[WarpTrace]:
    # LEGACY: main's decode_buffer ring loop as it was, which sasstrace.rs decode_rings ports; change
    # both together.
    ring = layout.ring_bytes
    slots = layout.slots
    slot_bytes = layout.slot_bytes
    read_slot = _slot_vector if profile == PROFILE_VECTOR else _slot_ustgr
    first = layout.keep == KEEP_FIRST
    warps: List[WarpTrace] = []
    ofs0: Optional[int] = None
    for i in layout.traced_rings:
        so = layout.status_off + layout.status_bytes * i
        ring_lo, buf_lo, idx, tag = struct.unpack_from("<IIII", raw, so)
        wt = WarpTrace(warp=layout.warp_of(i, first_warp), idx=i, seen=False, ring_off=-1)
        if tag != STATUS_MAGIC:
            if any(raw[so:so + 16]):
                wt.notes.append(f"status record carries tag {tag:#x}, not "
                                f"{STATUS_MAGIC:#x}: the warp's prologue did not write it")
            else:
                wt.notes.append("no status record: the warp never took the "
                                "traced path (not launched, or the launch has fewer warps)")
            warps.append(wt)
            continue
        if idx != i:
            raise SasstraceError(
                "sasstrace_decode",
                f"status record {i} names warp index {idx}: the prologue's "
                f"warp arithmetic disagrees with the host's")
        ofs = (ring_lo - buf_lo) & 0xffffffff
        want0 = ofs - i * ring
        if ofs0 is None:
            ofs0 = want0
            if not layout.rings_off_min <= ofs0 < layout.rings_off_min + ring \
                    or ofs0 % 16:
                raise SasstraceError(
                    "sasstrace_decode",
                    f"ring 0 sits at buffer offset {ofs0}, outside the alignment "
                    f"window [{layout.rings_off_min}, {layout.rings_off_min + ring})")
        elif want0 != ofs0:
            raise SasstraceError(
                "sasstrace_decode",
                f"warp {i}'s ring offset {ofs} is not ring 0's + {i} rings ({ofs0 + i * ring})")
        if ofs + ring > len(raw):
            raise SasstraceError(
                "sasstrace_decode",
                f"warp {i}'s ring at {ofs} runs past the buffer ({len(raw)})")
        wt.seen, wt.ring_off = True, ofs
        recs: List[Record] = []
        # keep "first": the last slot holds the newest record once the ring is full, never a kept one
        data = slots - 1 if first else slots
        for s in range(data):
            rec = read_slot(raw, ofs + s * slot_bytes, s, slots, i, first)
            if rec is not None:
                recs.append(rec)
        recs.sort(key=lambda r: r.seq)
        if first:
            wt.tail = read_slot(raw, ofs + data * slot_bytes, data, slots, i, True, True)
            if wt.tail is not None and wt.tail.seq == data:
                # exactly `slots` records: the last slot holds the last one, so nothing was dropped
                # (this counted one lost and hid the record)
                recs.append(wt.tail)
                wt.tail = None
        if recs or wt.tail is not None:
            newest = wt.tail.seq if wt.tail is not None else recs[-1].seq
            wt.total = newest + 1
            if first:
                # the first `data` records stay; once a later one overwrote the last slot, every record
                # past them, the tail's included, was dropped
                start, end = 0, min(newest + 1, data if wt.tail is not None else slots)
                wt.lost = newest + 1 - end
            else:
                start, end = max(0, newest + 1 - slots), newest + 1
                wt.lost = start
            if partial and not first:
                # a slot whose newest lap had not landed shows an older, stale record
                recs = [r for r in recs if r.seq >= wt.lost]
            seqs = [r.seq for r in recs]
            want = list(range(start, end))
            if seqs != want and partial:
                wt.missing = sorted(set(want) - set(seqs))
                wt.notes.append(
                    f"{len(wt.missing)} record(s) missing ({_spans(wt.missing)}): they were in flight "
                    "when the kernel stopped, or still landing when a live read copied the ring")
            elif seqs != want:
                missing = sorted(set(want) - set(seqs))[:6]
                extra = sorted(set(seqs) - set(want))[:6]
                raise SasstraceError(
                    "sasstrace_decode",
                    f"warp {i}: the ring's records are not the contiguous range "
                    f"{start}..{end - 1} (missing {missing}, extra {extra})")
            if newest >= (1 << 31):
                wt.notes.append("count_near_limit: the slot counter passed "
                                "2^31; a wrap at 2^32 would hide records")
        wt.records = recs
        warps.append(wt)
    return warps


# ---- the native ring decoder and the comparison of the two -------------------------------------------

def _decode_rings_native(raw: bytes, layout: Layout, *, first_warp: int,
                         profile: str, partial: bool = False) -> List[WarpTrace]:
    if layout.slots < 1 and layout.keep == KEEP_FIRST:
        # LEGACY: a keep "first" layout whose rings hold no slot (a stored document's ring smaller than
        # its slot) takes main's own code, which reads a tail at slot -1 there, a bug in main the crate does
        # not port. Keep "newest" reads no slot of such a ring, natively as in main.
        return _decode_rings_py(raw, layout, first_warp=first_warp, profile=profile, partial=partial)
    try:
        rings = _native.decode_rings(raw, layout, profile == PROFILE_VECTOR, partial)
    except _native.Refusal as r:
        raise _decode_refusal(r.code, layout, len(raw), **r.numbers) from None
    if rings is None:
        # LEGACY: a layout whose integers leave an int64, or whose values are
        # not plain ints, a float stride say, takes main's code, whose integers are unbounded
        # and which reads any number; both are absurd for a real capture. Removing the twin must turn both
        # cases into a documented refusal.
        return _decode_rings_py(raw, layout, first_warp=first_warp, profile=profile, partial=partial)
    warps = []
    for g in rings:
        wt = WarpTrace(warp=layout.warp_of(g.ring, first_warp), idx=g.ring, seen=g.seen, ring_off=g.ring_off)
        if not g.seen:
            wt.notes.append(NOTE_NO_STATUS if g.bad_tag is None else _note_bad_tag(g.bad_tag))
        else:
            wt.records = _packed_records(g.records)
            wt.total, wt.lost, wt.missing = g.total, g.lost, g.missing
            wt.tail = None if g.tail is None else _packed_records(g.tail)[0]
            if g.missing:
                wt.notes.append(_note_missing(g.missing))
            if g.near_limit:
                wt.notes.append(NOTE_NEAR_LIMIT)
        warps.append(wt)
    return warps


def _warps_differ(py: List[WarpTrace], nat: List[WarpTrace]) -> Optional[str]:
    """The first difference between two decodes' warps, by warp and field, or None."""
    if len(py) != len(nat):
        return f"{len(py)} warps in Python, {len(nat)} native"
    for a, b in zip(py, nat):
        for f in fields(WarpTrace):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if f.name == "records":
                why = _records_differ(x, y)
            else:
                why = None if x == y else f"{x!r} in Python, {y!r} native"
            if why:
                return f"warp {a.warp} (ring {a.idx}) {f.name}: {why}"
    return None


def _records_differ(py: List[Record], nat: List[Record]) -> Optional[str]:
    """The first difference between two record lists, by index and field, or None."""
    if len(py) != len(nat):
        return f"{len(py)} records in Python, {len(nat)} native"
    for k in range(len(py)):
        a, b = py[k], nat[k]
        if a != b:
            name = next((f.name for f in fields(Record) if getattr(a, f.name) != getattr(b, f.name)), "?")
            return (f"[{k}] (seq {a.seq}) {name} is {getattr(a, name, a)!r} in Python, "
                    f"{getattr(b, name, b)!r} native")
    return None


def _snapshot(buf) -> bytes:
    """``buf``'s bytes as one immutable ``bytes``, which both decoders read whatever the caller does to its
    buffer meanwhile, in bytes whatever a view's item size. Only an exact ``bytes`` is kept as it is: a
    subclass can say any length, and libtracedec reads as many bytes as the length
    says, so it is copied through its buffer, whose length is the real one."""
    return buf if type(buf) is bytes else bytes(memoryview(buf))


def decode_buffer(raw: bytes, layout: Layout, *, first_warp: int,
                  profile: Optional[str] = None, partial: bool = False) -> Decoded:
    profile = profile or layout.profile
    raw = _snapshot(raw)
    if len(raw) < layout.buf_bytes:
        raise SasstraceError(
            "sasstrace_decode",
            f"the buffer read back {len(raw)} bytes, the layout needs {layout.buf_bytes}")
    guard = guard_report(raw, layout)
    # a set's header is an entry a grid warp, and the first traced warp's reads as a range's does
    magic, hdr_first, hdr_n, hdr_log2 = struct.unpack_from("<IIII", raw,
                                                           layout.header_entry_off(first_warp))
    ring_log2 = layout.ring_bytes.bit_length() - 1
    if magic != BUF_MAGIC or hdr_first != first_warp or hdr_n != layout.n_warps \
            or hdr_log2 != ring_log2:
        # Another request's header (our magic) reads as fields; an overwritten one is the kernel's data, so
        # it reads as four words (demo3_vregs' float4 stores read back as "count 3193213779, ring 2^144").
        foreign = magic == BUF_MAGIC
        seen = (f"magic {magic:#x}, first {hdr_first}, count {hdr_n}, ring "
                f"2^{hdr_log2}" if foreign else
                f"it reads {magic:#010x} {hdr_first:#010x} {hdr_n:#010x} {hdr_log2:#010x}")
        asked = (f"{BUF_MAGIC:#x}, {first_warp}, {layout.n_warps}, 2^{ring_log2}"
                 if foreign else
                 f"{BUF_MAGIC:#010x} {first_warp:#010x} {layout.n_warps:#010x} "
                 f"{ring_log2:#010x}: magic, first warp, count, log2 ring bytes")
        why = (f"; the kernel also wrote {guard['bytes']} byte(s) of the "
               f"{layout.guard_bytes}-byte zero guard in front of the header, so it "
               f"writes past the end of one of its own buffers (the worker places "
               f"the trace buffer after them) — check the plan's buffer sizes "
               f"against what the grid writes" if guard else
               # zeros stored past a buffer leave no mark in a zero guard
               "; a store overwrote its magic word and left no nonzero byte in the "
               f"{layout.guard_bytes}-byte zero guard in front of it: it wrote zeros "
               "through the guard (which cannot show them) or jumped over it (a stride "
               "longer than the guard). That is the kernel writing past one of its own "
               "buffers — check the plan's buffer sizes against what the grid writes"
               if magic != BUF_MAGIC else
               "; it carries the trace's magic word but other fields and the zero guard in front of it "
               "is clean, so the buffer read back is most likely not the one this request placed (a "
               "stale or foreign readback); a kernel store of those exact words would read the same")
        raise SasstraceError(
            "sasstrace_decode",
            f"the buffer header is not the request's: {seen} (asked {asked}){why}",
            detail={"header": "foreign" if foreign else "overwritten",
                    **({"guard": guard} if guard else {})})
    warps = _native.run(
        "decode_buffer",
        lambda: _decode_rings_py(raw, layout, first_warp=first_warp, profile=profile, partial=partial),
        lambda: _decode_rings_native(raw, layout, first_warp=first_warp, profile=profile, partial=partial),
        _warps_differ)
    return Decoded(first_warp=first_warp, n_warps=layout.n_warps, ring_bytes=layout.ring_bytes, warps=warps,
                   guard=guard, keep=layout.keep)


# How a stored capture's records file holds the buffer (docs/SASS_TRACE.md §7): "zlib", because
# a buffer is mostly unwritten zeros (a 96 MiB one filled a 2 GiB retention in 21 captures);
# a document without the key is the raw buffer, as every older capture stored it.
RECORDS_ENCODING = "zlib"


def stored_records(raw: bytes) -> Tuple[bytes, str]:
    """The bytes a capture stores for its read-back buffer and their ``records_encoding``."""
    return zlib.compress(raw, 1), RECORDS_ENCODING


def records_of(data: bytes, doc: dict) -> bytes:
    """The read-back buffer from a stored records file and its document. An encoding this code does not
    know refuses ``sasstrace_decode``: guessing would decode another layout's bytes as records. A file
    that inflates past the buffer its document's layout allocates refuses too, so an imported capture
    cannot make the reader inflate without bound."""
    enc = doc.get("records_encoding")
    if enc is None:
        return data
    if enc != RECORDS_ENCODING:
        raise SasstraceError("sasstrace_decode",
                             f"the stored records are encoded {enc!r}, which this code does not read")
    try:
        limit = Layout.of_document(doc).buf_bytes
    except (KeyError, TypeError, ValueError) as e:
        raise SasstraceError("sasstrace_decode", f"the document names no ring layout ({e!r}), so its "
                             "stored records cannot be bounded") from None
    inflate = zlib.decompressobj()
    try:
        raw = inflate.decompress(data, limit + 1)
    except zlib.error as e:
        raise SasstraceError("sasstrace_decode", f"the stored records do not inflate: {e}") from None
    if len(raw) > limit or inflate.unconsumed_tail or not inflate.eof:
        raise SasstraceError("sasstrace_decode", f"the stored records do not inflate to at most the "
                             f"{limit}-byte buffer the document's layout allocates")
    return raw


def guard_report(raw: bytes, layout: Layout) -> Optional[dict]:
    """``{bytes, first, last, words}`` of what the kernel wrote into the zero guard, or None."""
    return zero_guard(bytes(raw[:layout.guard_bytes]))


def _zero_guard_py(zone: bytes, fill: bytes = b"") -> Optional[dict]:
    # LEGACY: main's zero_guard, which native/tracedec/src/guard.rs scan_guard ports; change both
    # together. A guard whose length is no multiple of 4 raises struct.error when the scan reaches its
    # last, short word, and the native scan raises the same.
    g = len(zone)
    diff = zone
    if fill and g:
        want = (fill * (g // len(fill) + 1))[:g]
        if zone == want:
            return None
        # XOR with the fill: the bytes that differ are the nonzero ones, as in a zero guard
        diff = (int.from_bytes(zone, "little")
                ^ int.from_bytes(want, "little")).to_bytes(g, "little")
    n_same = diff.count(0)
    if g <= 0 or n_same == g:
        return None
    first = g - len(diff.lstrip(b"\0"))
    last = len(diff.rstrip(b"\0")) - 1
    words = []
    for off in range(first & ~3, g, 4):
        if struct.unpack_from("<I", diff, off)[0]:
            words.append([off, struct.unpack_from("<I", zone, off)[0]])
            if len(words) == 8:
                break
    return {"bytes": g - n_same, "first": first, "last": last, "words": words}


def zero_guard(zone: bytes, fill: bytes = b"") -> Optional[dict]:
    """``{bytes, first, last, words}`` of the bytes in a guard that differ from its fill (the first
    8 such words as ``[offset, word read back]``), or None when it is intact. The fill is ``fill``
    repeated from the guard's start, zeros when empty; ktime's record guard reads it with
    runner.GUARD_FILL."""
    zone, fill = _snapshot(zone), _snapshot(fill)
    return _native.run("zero_guard", lambda: _zero_guard_py(zone, fill), lambda: _native.zero_guard(zone, fill),
                       lambda a, b: None if a == b else f"Python {a!r}, native {b!r}")

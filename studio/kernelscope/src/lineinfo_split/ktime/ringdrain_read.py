"""D21 reader: a drained ring's batches, warp by warp, from each warp's head in the record and the
fixed and pool buffers that KernelBox returned (``count_prefixed``, driver/ringdrain.py).

A warp's head is 4 words: bytes written (P), waits written (bit 31: a chunk was overwritten
before any tail copied it; bit 30: the full pool refused one of its chunks), its global warp
index, and ``ur_due``. The warp wrote ceil(P / Q) chunks. Chunk k below F is in row k of the
fixed buffer; chunk F and later are in the pool slot whose owner names (warp, k). A chunk found
in neither place is lost. The lost waits are the waits written minus the waits in the batches
found, so every lost wait is counted, whatever lost it, on every warp whose byte count stayed
below the ring's 4 GiB limit. On a warp whose count wrapped past it the waits word cannot be
trusted, so the lost line names the limit and counts that warp's lost chunks instead.
Should a chunk ever be copied twice, the copy in the higher pool slot is the later one.

Pure: bytes in, batches out. ``report_stats.decode_batches`` turns the batches into samples, as
it does for the D14 ring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .driver.ringdrain import (DRAIN_GROUP_SLOTS, HEAD_FLAG_BITS, HEAD_OVERRUN_BIT,
                               HEAD_POOL_FULL_BIT, OWNER_MAGIC, DrainSizes, due_ceiling,
                               resize_for_counter)


@dataclass
class DrainImage:
    """The two buffers of one run, indexed once."""
    sizes: DrainSizes
    fixed: bytes
    pool: bytes
    rows_used: int                  # fixed rows after row 0 that some warp wrote
    counter: int                    # pool slots handed out, 8 at a time (one group past a refusal)
    owners: Dict[Tuple[int, int], int] = field(default_factory=dict)  # (warp, chunk) -> slot
    missing: Tuple[str, ...] = ()   # the buffers the run did not return ("fixed buffer", "pool")
    pool_chunks: Dict[int, List[int]] = field(default_factory=dict)  # warp -> its pool chunks


@dataclass
class WarpDrain:
    """One warp's drained ring: its batches in order, and one ``(seq, None)`` gap for each run of
    lost chunks, ``seq`` being the run's first batch. The head counted every wait the warp
    wrote; the lost waits are those the chunks found lack, except on a ``wrapped`` warp, whose
    waits word is not used (``warp_drain``)."""
    warp: int
    bytes_written: int
    chunks: int
    lost_chunks: int
    waits_written: int
    waits_found: int
    overrun: bool
    batches: List[Tuple[int, Optional[tuple]]]
    lost_pool: int = 0              # the lost chunks at or past the fixed rows (pool chunks)
    pool_full: bool = False         # the full pool refused one of its chunks (HEAD_POOL_FULL_BIT)
    unknown: int = 0                # found batches whose tag the plan never wrote (a drain bug)
    batch_count: int = 0            # the batches the warp wrote up to bytes_written
    at_limit: bool = False          # the drain stopped at the ring's 4 GiB limit
    wrapped: bool = False           # the byte count wrapped past 2 ** 32: waits word not used
    limit_chunks: int = 0           # lost chunks from the ceiling on, of a trusted head

    @property
    def lost_waits(self) -> int:
        return max(0, self.waits_written - self.waits_found)

    @property
    def excess(self) -> bool:
        """More waits came back than the head counted: only a drain bug does that."""
        return self.waits_found > self.waits_written


def _n(count: int, noun: str) -> str:
    """``1 chunk``, ``2 chunks``."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _word(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0] if off + 4 <= len(buf) else 0


def read_image(fixed: Optional[bytes], pool: Optional[bytes], sizes: DrainSizes) -> DrainImage:
    """Index the pool's owners: every slot below the counter (and the pool) whose owner carries
    this run's magic. A slot of a taken group that its warp never used has no owner. A buffer
    the run did not return is None; it reads as empty and the image names it ``missing``."""
    missing = tuple(name for name, buf in (("fixed buffer", fixed), ("pool", pool))
                    if buf is None)
    fixed, pool = bytes(fixed or b""), bytes(pool or b"")
    img = DrainImage(sizes=sizes, fixed=fixed, pool=pool, rows_used=_word(fixed, 0),
                     counter=_word(pool, 0), missing=missing)
    q = sizes.chunk_bytes
    for slot in range(min(img.counter, sizes.pool_slots)):
        off = sizes.pool_offset(slot)
        if off + sizes.slot_bytes > len(pool):
            break
        warp, chunk, magic = struct.unpack_from("<III", pool, off + q)
        if magic == OWNER_MAGIC:
            key = (warp, chunk)
            img.owners[key] = max(slot, img.owners.get(key, -1))
    for warp, chunk in sorted(img.owners):
        img.pool_chunks.setdefault(warp, []).append(chunk)
    return img


def chunk_bytes_of(img: DrainImage, warp: int, chunk: int) -> Optional[bytes]:
    """Chunk ``chunk`` of ``warp`` as copied, or None when no copy of it came back."""
    s = img.sizes
    q = s.chunk_bytes
    if chunk < s.fixed_slots:
        if chunk > 0 and chunk > img.rows_used:
            return None
        off = s.fixed_offset(chunk, warp)
        data = img.fixed[off:off + q]
        # Word 0 of a copied chunk is its first batch's tag, never 0.
        return data if len(data) == q and _word(data, 0) != 0 else None
    slot = img.owners.get((warp, chunk))
    if slot is None:
        return None
    off = s.pool_offset(slot)
    return img.pool[off:off + q]


def warp_drain(img: DrainImage, head: Sequence[int], batch_words: int,
               waits_of: Mapping[int, int], tag_bits: int = 0) -> WarpDrain:
    """One warp's batches from its 4 head words, oldest first, as ``(seq, words)``, with one
    ``(seq, None)`` gap for each run of lost chunks, so a warp that wrote far more than the
    buffers hold costs an entry per batch found, not per batch written. ``waits_of``: tag ->
    the waits its batch writes (the plan's ``waits``), so the waits found can be held against
    the waits the head counted. ``tag_bits`` as the ring's record gives it: a packed bracket's
    tag is word 0's low bits.

    The head is trusted while P >= due - 2Q: no copy lets the due count run more than 2Q past
    the byte count, so only a byte count that wrapped past 2 ** 32 breaks it. A trusted head is
    read in full, its waits word and flags included (every counted wait writes a word of its
    batch, so the count stays below the flag bits while P has not wrapped). If its ``ur_due``
    stands at ``due_ceiling``, the drain stopped there (``at_limit``), and the chunks from the
    ceiling on never came back: they are lost and counted, as ``limit_chunks``.

    A head that is not trusted (``wrapped``) also reached the limit. Only the chunks below
    due - 2Q are read, the ones the drain had its turn on. Its waits word and flags are not used,
    because past the limit the count may run into the flag bits, so it counts no lost waits: the
    lost line names the limit and gives its lost chunks."""
    p, written, warp, due = (int(head[k]) for k in range(4))
    s = img.sizes
    q = s.chunk_bytes
    wrapped = p < due - 2 * q
    if wrapped:
        p = due - 2 * q                       # the chunks the drain had its turn on
    at_limit = wrapped or due >= due_ceiling(q)
    tag_mask = (1 << tag_bits) - 1 if tag_bits else 0xffffffff
    stride = 4 * batch_words
    per_chunk = q // stride
    chunks = -(-p // q)
    # Only chunks that may have come back are looked at: the fixed rows up to the rows used,
    # then this warp's pool owners, both in chunk order.
    found_ks = [k for k in range(min(chunks, s.fixed_slots, img.rows_used + 1))
                if chunk_bytes_of(img, warp, k) is not None]
    found_ks += [k for k in img.pool_chunks.get(warp, ()) if s.fixed_slots <= k < chunks]
    batches: List[Tuple[int, Optional[tuple]]] = []
    found = unknown = after = 0                # after: the first chunk not yet walked
    for k in found_ks:
        if k > after:
            batches.append((after * per_chunk, None))
        data = chunk_bytes_of(img, warp, k)
        for i in range(min(per_chunk, (p - k * q) // stride)):
            words = struct.unpack_from(f"<{batch_words}I", data, i * stride)
            tag = words[0] & tag_mask
            if tag in waits_of:
                found += int(waits_of[tag])
            else:
                unknown += 1
            batches.append((k * per_chunk + i, words))
        after = k + 1
    if after < chunks:
        batches.append((after * per_chunk, None))
    pool_found = sum(1 for k in found_ks if k >= s.fixed_slots)
    # A trusted warp at the ceiling: no block copies chunk due / Q - 2 or any chunk after it.
    limit_chunks = max(0, chunks - (due // q - 2)) if at_limit and not wrapped else 0
    return WarpDrain(warp=warp, bytes_written=p, chunks=chunks,
                     lost_chunks=chunks - len(found_ks),
                     waits_written=found if wrapped else written & ~HEAD_FLAG_BITS,
                     waits_found=found,
                     overrun=not wrapped and bool(written & HEAD_OVERRUN_BIT), batches=batches,
                     lost_pool=max(0, chunks - s.fixed_slots) - pool_found,
                     pool_full=not wrapped and bool(written & HEAD_POOL_FULL_BIT),
                     unknown=unknown, batch_count=p // stride, at_limit=at_limit,
                     wrapped=wrapped, limit_chunks=limit_chunks)


def drain_lost_note(warps: Sequence[WarpDrain], img: DrainImage,
                    can_overwrite: bool = True) -> Optional[str]:
    """The line a run that lost waits earns, on the result and the page; None when every wait
    came back. It gives the lost waits (the waits each warp wrote minus those found), names
    every cause the heads and the counter show, and says whether a second run keeps them.
    ``can_overwrite``: the plan has a tail that may leave a due chunk behind
    (``RingDrainPlan.can_overwrite``); without one an overwrite is a drain bug. The ring's
    4 GiB limit is a cause of its own: a trusted warp at the ceiling counts its waits and its
    ``limit_chunks`` like any warp, and a ``wrapped`` warp counts no waits, so the limit's
    sentence names it and gives its lost chunks."""
    wrapped = [w for w in warps if w.wrapped]
    ceiling = [w for w in warps if w.limit_chunks]
    tail = ""
    if ceiling:
        cut = sum(w.limit_chunks for w in ceiling)
        tail += (f" On {_n(len(ceiling), 'warp')} the ring's byte count reached its 4 GiB limit, "
                 f"so the drain stopped there, and {_n(cut, 'chunk')} written after it "
                 f"{'is' if cut == 1 else 'are'} lost.")
    if wrapped:
        gone = sum(w.lost_chunks for w in wrapped)
        tail += (f" On {_n(len(wrapped), 'warp')} the ring's byte count ran past its 4 GiB "
                 f"limit, so the drain stopped there, and the waits written after it cannot be "
                 f"counted"
                 + (f"; {_n(gone, 'chunk')} before the limit did not come back, and the cause "
                    f"cannot be read" if gone else "") + ".")
    if tail:
        tail += " That is a limit of CUDA Explorer's ring, not a bug in your kernel."
    hit = [w for w in warps if not w.wrapped and (w.lost_chunks or w.lost_waits or w.excess)]
    if not hit:
        return tail.strip() or None
    excess = " Some warp's chunks hold more waits than it wrote, so this is a drain bug."
    lost = [w for w in hit if w.lost_chunks or w.lost_waits]
    if not lost:
        return (f"No wait was lost on {_n(len(warps) - len(wrapped), 'warp')}, but some warp's "
                f"chunks hold more waits than it wrote, so this is a drain bug." + tail)
    waits = sum(w.lost_waits for w in lost)
    chunks = sum(w.lost_chunks for w in lost)
    text = (f"{_n(waits, 'wait')} lost in {_n(chunks, 'chunk')} on {len(lost)} of "
            f"{_n(len(warps), 'warp')}, counted from the waits each warp wrote.")
    tail += excess if any(w.excess for w in hit) else ""
    if img.missing:
        # Without the buffer no cause can be read: the heads count the waits, nothing else.
        return (text + f" The run did not return the drain's {' or '.join(img.missing)}, so "
                f"every chunk kept there reads as lost, and the cause is not known." + tail)
    s = img.sizes
    over = [w for w in hit if w.overrun]
    # The counter counts slots taken 8 at a time, so it can pass the pool with no chunk refused,
    # and a lost pool chunk may be an overwritten one: only a head's pool-full bit shows that the
    # pool refused a chunk.
    full = any(w.pool_full for w in hit)
    # A lost fixed chunk on a warp whose head saw no overwrite, or a lost pool chunk short of the
    # ceiling on a warp whose head saw neither an overwrite nor a refusal, has no cause: the
    # drain lost it. (Every chunk from the ceiling on is a pool chunk: the ceiling is far past F.)
    unexplained = [w for w in hit if not w.overrun
                   and (w.lost_chunks > w.lost_pool
                        or (w.lost_pool > w.limit_chunks and not w.pool_full))]
    # Waits lost from chunks that came back (a batch with a tag the plan never wrote, or a warp
    # that lost waits with every chunk back) have no cause either.
    uncounted = [w for w in lost if w.lost_waits and (w.unknown or not w.lost_chunks)]
    if full:
        # The slots the trusted heads asked for: each warp's pool chunks short of the ceiling,
        # in whole groups, as a pool that never filled would have handed them out. A warp the
        # full pool refused takes no more groups, so the counter no longer counts them.
        asked = sum(-(-max(0, w.chunks - w.limit_chunks - s.fixed_slots) // DRAIN_GROUP_SLOTS)
                    * DRAIN_GROUP_SLOTS for w in warps if not w.wrapped)
        second, why = resize_for_counter(s, asked)
        text += f" The pool of {s.pool_slots} slots was full ({asked} were asked for), and "
        if second is None:
            text += f"{why}."
        else:
            kept = ("the chunks the full pool lost" if over or unexplained or uncounted or tail
                    else "them all")
            text += f"a second run with {second.pool_slots} slots keeps {kept}."
    if over:
        text += (f" On {_n(len(over), 'warp')} the ring overwrote a chunk before any tail could "
                 f"copy it, so a bigger pool does not bring those waits back")
        text += ("; the ring_drain_deferred warning names the tails that could not copy."
                 if can_overwrite else
                 ", and no tail of this kernel leaves a chunk behind, so the overwrite is a "
                 "drain bug.")
    if not full and not over and not tail:
        text += (" Neither a full pool nor an overwritten chunk explains them, so this is a "
                 "drain bug.")
    else:
        if unexplained:
            text += (f" Neither cause explains the chunks lost on "
                     f"{_n(len(unexplained), 'warp')} whose head saw no overwrite, so those are a "
                     f"drain bug.")
        if uncounted:
            text += (f" On {_n(len(uncounted), 'warp')} waits were lost from chunks that came "
                     f"back. That is a drain bug: a bug in CUDA Explorer's ring drain, not in your "
                     f"kernel.")
    return text + tail

"""The address map (docs/SASS_TRACE.md §3e): which bytes of the run's buffers, and of a block's shared memory,
the whole grid read and which it wrote, from one dispatch.

Every warp of the grid runs the instrumented copy, which keeps no ring. Before each memory row whose address
the host can form (slots.address_form), every lane that runs the row forms its address from the row's own
source registers, finds the buffer it falls in by the buffer's pointer parameter, and sets the bits of the
bytes it touches in that buffer's read or write bitmap (an atomic sets both): one bit per ``k`` bytes, by
test-then-set (a load of the bitmap word, then REDG.E.OR only where a bit is missing, so a hot word costs a
load, not an atomic, once its bits are set). A shared address sets bits in one shared bitmap by its offset in
the block's window, the same for every block. An address in no buffer, or a shared offset past the window,
goes to a list of ``{address, row, bytes, access}`` entries, capped, whose count is kept. A row the map cannot
follow is named with its reason, never guessed.

A TMA row (UTMALDG, UTMASTG, UTMAREDG) names its bytes by a tensor map. Its probe runs on the lowest lane of
the warp that runs the row, once per copy, and writes a TMA entry: the row, the op and rank, the map's
address, the shared tile's address, the coordinates and the map's leading words (tensormap.words_read). The
host decodes each entry's map and expands the copy into the global bytes it moves (tensormap.moved), which it
sets in the buffers' bitmaps by the pointers the prologue wrote, and the shared tile's bytes in shared's.

The map's region, at Layout.addrmap_off: a 16-byte head {list count, TMA count, 0, 0}, each buffer's pointer
(8 bytes, as the prologue reads it), LIST_CAP 16-byte list entries {addr_lo, addr_hi, row, info},
``tma_cap`` TMA entries of TMA_ENTRY_BYTES, then each buffer's read bitmap and its write bitmap, then
shared's two, each a whole number of 32-bit words.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import STATUS_MAGIC, Guard, Layout, SasstraceError
from . import slots as _slots
from . import tensormap as _tensormap

#: the list's entries; its count keeps counting past them
LIST_CAP = 4096
LIST_ENTRY_BYTES = 16
HEAD_BYTES = 16
#: the TMA entries a map keeps when the kernel has a TMA row the map follows; its count keeps counting past
#: them, and the document names the copies past the cap
TMA_CAP = 8192
#: a TMA entry: {row, info, map_lo, map_hi, shared address, coordinates 0..4} from 0, the map's words from
#: TMA_WORDS_OFF
TMA_ENTRY_BYTES = 128
TMA_WORDS_OFF = 0x40
TMA_OP_CODES = {"load": 0, "store": 1, "reduce": 2}
TMA_OPS_BY_CODE = {v: k for k, v in TMA_OP_CODES.items()}
#: the global access a TMA copy makes, and the shared one
TMA_ACCESS = {"load": ("read", "write"), "store": ("write", "read"), "reduce": ("read-write", "read")}
#: the coarsest granularity the map takes: a bit per 64 KiB
LOG2K_MAX = 16
#: sm_90 and later reserve the first 1 KiB of a block's shared window (the .nv.shared.reserved symbols), so
#: a kernel's own shared bytes start at 0x400 (an S3 trace's UBLKCP wrote 0x400 on the RTX PRO 6000)
SHARED_RESERVED = 0x400
#: the arches whose rows the map's probes are spelled for: global ops there take a plain address pair and the
#: kernel's memory descriptor, as the trace's own prologue and the hang kit's REDG.E.OR do
ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
#: the ranges a document keeps per bitmap (the first ones by address); its ``unique`` bytes and ``ranges_total``
#: still count them all, and the CSV export says how many it left out
RANGES_KEPT = 4096

ACCESS_BITS = {"read": 1, "write": 2, "read-write": 3}
ACCESS_NAMES = {v: k for k, v in ACCESS_BITS.items()}
SPACE_BITS = {"global": 0, "generic": 0, "shared": 1}


@dataclass(frozen=True)
class MapBuffer:
    """One buffer the map follows: a pointer parameter, where the kernel reads its pointer (``cbank``, its
    ``c[0x0]`` offset) and how many bytes the run gives it."""
    param: int
    cbank: int
    bytes: int
    name: str = ""


@dataclass(frozen=True)
class AddrMap:
    """The map one build carries: its buffers, the block's shared window, ``log2k``, the granularity of the
    buffers' bitmaps (a bit per ``2**log2k`` bytes; shared memory takes a bit per byte), and the TMA entries
    it keeps (none when no TMA row is followed), whose maps the host decodes for ``arch``."""
    buffers: Tuple[MapBuffer, ...]
    shared_bytes: int
    log2k: int = 0
    list_cap: int = LIST_CAP
    tma_cap: int = 0
    arch: str = ""

    @property
    def k(self) -> int:
        return 1 << self.log2k

    def offsets(self) -> dict:
        """Byte offsets in the region: ``list`` (the head), ``bases`` (each buffer's pointer), ``entries``,
        ``tma``, ``buffers`` [(read, write, words)], ``shared`` (read, write, words) and ``bytes``, the
        region's size (64-byte aligned)."""
        entries = HEAD_BYTES + -(-8 * len(self.buffers) // 16) * 16
        tma = entries + LIST_ENTRY_BYTES * self.list_cap
        off = tma + TMA_ENTRY_BYTES * self.tma_cap
        bufs = []
        for b in self.buffers:
            w = bitmap_words(b.bytes, self.log2k)
            bufs.append((off, off + 4 * w, w))
            off += 8 * w
        w = bitmap_words(self.shared_bytes, 0)
        shared = (off, off + 4 * w, w)
        off += 8 * w
        return {"list": 0, "bases": HEAD_BYTES, "entries": entries, "tma": tma, "buffers": bufs,
                "shared": shared, "bytes": -(-off // 64) * 64}

    @property
    def region_bytes(self) -> int:
        return self.offsets()["bytes"]

    def record(self) -> dict:
        """The map as a plan or document states it."""
        return {"k": self.k, "list_cap": self.list_cap, "tma_cap": self.tma_cap,
                "shared_bytes": self.shared_bytes,
                "buffers": [{"param": b.param, "name": b.name, "bytes": b.bytes} for b in self.buffers]}


def bitmap_words(nbytes: int, log2k: int) -> int:
    """The 32-bit words of a bitmap with a bit per ``2**log2k`` of ``nbytes`` bytes."""
    bits = -(-int(nbytes) // (1 << log2k))
    return -(-bits // 32)


def choose_log2k(buffers: Sequence[MapBuffer], shared_bytes: int, room: int,
                 list_cap: int = LIST_CAP, tma_cap: int = 0) -> int:
    """The finest granularity whose region fits in ``room`` bytes, or a refusal naming the coarsest's size."""
    for s in range(LOG2K_MAX + 1):
        if AddrMap(tuple(buffers), shared_bytes, s, list_cap, tma_cap).region_bytes <= room:
            return s
    need = AddrMap(tuple(buffers), shared_bytes, LOG2K_MAX, list_cap, tma_cap).region_bytes
    raise SasstraceError(
        "sasstrace_no_budget",
        f"the address map needs {need} bytes even at a bit per {1 << LOG2K_MAX} bytes, and the read-back "
        f"budget leaves {room}: give it a larger readback_bytes")


def buffers_of(args_spec: Sequence[dict], layout_params: Optional[dict],
               names: Optional[Sequence[str]] = None) -> Tuple[List[MapBuffer], List[str]]:
    """The map's buffers: each plain ``buffer`` argument, whose pointer the kernel reads at its parameter's
    ``c[0x0]`` offset (``layout_params``, ktime.driver.cubin_io.param_layout), and its bytes. A packed,
    placed or hidden buffer, a tensor map or a parameter block is not one: the notes say why."""
    from .. import abi as _abi
    notes: List[str] = []
    if not layout_params:
        return [], ["the cubin states no parameter layout (no EIATTR_PARAM_CBANK): no buffer is mapped"]
    offs = {o: off for o, off, _n in layout_params["params"]}
    out: List[MapBuffer] = []
    for i, a in enumerate(args_spec or ()):
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        name = (names[i] if names and i < len(names) and names[i] else "") or a.get("name") or f"param {i}"
        if a.get("hidden"):
            # a tensor map's own buffer, say: no parameter holds its pointer
            notes.append(f"{name} is passed to the kernel through no parameter of its own: not mapped, so its "
                         "accesses are listed")
            continue
        if a.get("pack") or a.get("place"):
            notes.append(f"{name} is packed or placed, not a pointer parameter of its own: not mapped")
            continue
        elem = a.get("elem")
        if elem not in _abi.ELEM_BYTES or i not in offs:
            notes.append(f"{name}: its element type or parameter offset is unknown: not mapped")
            continue
        out.append(MapBuffer(param=i, cbank=layout_params["base"] + offs[i],
                             bytes=int(a.get("count") or 0) * _abi.ELEM_BYTES[elem], name=name))
    return [b for b in out if b.bytes > 0], notes


@dataclass(frozen=True)
class Probe:
    """One address a memory row touches, as the map follows it: the row's address form (or one of a
    two-address row's), the bytes each lane touches, how, and the row's guard."""
    row: int
    form: dict
    bytes: int
    access: str
    guard: Guard


def probes(texts: Sequence[str], rows: Sequence[int], classify, arch: Optional[str]
           ) -> Tuple[Dict[int, List[Probe]], Dict[int, str]]:
    """``(probes by row, why by row)`` for the rows the copy carries: every memory row's addresses the map
    follows, and for every memory row or address it does not, why."""
    out: Dict[int, List[Probe]] = {}
    why: Dict[int, str] = {}
    for i in rows:
        text = texts[i]
        root = _slots.root_of(text)
        if root not in _slots.MEMORY_ROOTS:
            continue
        guard = _slots.guard_of(text)
        if guard.kind == "never":
            continue
        rw = _slots.classify_row(classify, text, i)
        held = None if rw.unknown else set(rw.reads)
        if root in _slots.TMA_OPS:
            form, no = _tma_probe_form(text, held, guard, arch)
            if form is None:
                why[i] = no
            else:
                out[i] = [Probe(i, form, 0, TMA_ACCESS[form["op"]][0], guard)]
            continue
        form, no = _slots.address_form(text, held, arch)
        if form is None:
            why[i] = no or f"{root}: no address form"
            continue
        nbytes = _slots.access_bytes(text)
        notes = list(form.get("notes") or ())
        kept: List[Probe] = []
        for f in [form, *(form.get("more") or ())]:
            space, access = f.get("space"), f.get("access")
            if "size" in f:
                notes.append(f"its {space} bytes {f['operand']} are a bulk copy's, whose size the map does not "
                             "follow yet")
            elif space == "local":
                notes.append("local memory is each thread's own stack: not mapped")
            elif access not in ACCESS_BITS:
                notes.append(f"a {access or 'non-'}access touches no byte: not mapped")
            elif nbytes is None:
                notes.append(f"the bytes each lane touches at {f['operand']} are unknown: not mapped")
            elif held is not None and any(r not in held for r in f["regs"]):
                notes.append(f"the address {f['operand']} reads a register the row's reads do not name: "
                             "not mapped")
            else:
                kept.append(Probe(i, {k: v for k, v in f.items() if k not in ("more", "notes")}, nbytes,
                                  access, guard))
        if kept:
            out[i] = kept
        if notes:
            why[i] = "; ".join(notes)
    return out, why


def _tma_probe_form(text: str, held, guard: Guard, arch: Optional[str]) -> Tuple[Optional[dict], Optional[str]]:
    """A TMA row's probe form, ``{tma, op, rank, map, coords, smem}`` (registers by name), or why the map
    does not follow the row. As a trace's TMA rows (slots.map_slots), only an unguarded row: a false guard may
    leave no map address."""
    if held is None:
        return None, "the row's reads are unknown, so its map and coordinates are not read"
    form, no = _slots.tma_form(text, held)
    if form is None:
        return None, no
    if guard.kind != "none":
        return None, "a guarded TMA row: its map is not read, since a false guard may leave no address"
    if form["op"] == "prefetch":
        return None, "a TMA prefetch brings bytes into L2 and touches none of the kernel's own: not mapped"
    if form["im2col"]:
        return None, "an im2col copy's pixel box is not decoded: not mapped"
    if not _tensormap.words_read(arch or ""):
        return None, f"no tensor-map layout learned for {arch}: its copies are not expanded"
    smem = _slots.tma_tile(form)
    if smem not in held:
        return None, f"the read records lack {smem}, the shared tile's address: not mapped"
    return {**form, "tma": True, "smem": smem, "space": "global"}, None


# ---- the host's reading of the region -------------------------------------------------------------------

#: the bitmap bytes scan_bitmap reads at a time (a multiple of 8): its arrays are a few times this, whatever
#: the map's size
SCAN_BYTES = 1 << 20


def _popcount(words) -> int:
    import numpy as np
    return int(np.bitwise_count(words).sum(dtype=np.int64))


def scan_bitmap(bitmap, log2k: int, nbytes: int, keep: Optional[int] = RANGES_KEPT,
                extra: Sequence[Tuple[int, int]] = ()) -> Tuple[int, int, List[Tuple[int, int]]]:
    """``(ranges, bytes, kept)`` of a bitmap with a bit per ``2**log2k`` bytes (bit ``j`` of byte ``i`` is
    bit ``8i + j``, as the probes' 32-bit words lie in memory): how many runs of set bits it holds, how many
    of the buffer's ``nbytes`` bytes they cover, and the first ``keep`` (None: all) as ``[lo, hi)`` byte
    ranges clipped to ``nbytes``. ``extra`` ``[lo, hi)`` bit ranges count as set too (a TMA copy's).

    It reads 64-bit words a chunk of SCAN_BYTES at a time: a run starts at a set bit whose previous bit is
    clear and ends at a clear bit whose previous bit is set, so popcounts count every run and every set bit,
    and bits are visited one by one only for the runs it keeps."""
    import numpy as np
    view = memoryview(bitmap).cast("B")
    n = len(view)
    extra = _tensormap.merge_ranges([[lo, hi] for lo, hi in extra if hi > lo])     # sorted, apart
    total = ones = 0
    kept: List[Tuple[int, int]] = []
    open_at: Optional[int] = None
    carry = np.uint64(0)
    last_bit = -(-int(nbytes) >> log2k) - 1         # the bit that covers the buffer's last byte
    last_set = False
    ei = 0
    for c0 in range(0, n, SCAN_BYTES):
        part = view[c0:c0 + SCAN_BYTES]
        b0, b1 = 8 * c0, 8 * (c0 + len(part))
        while ei < len(extra) and extra[ei][1] <= b0:
            ei += 1
        mine, j = [], ei
        while j < len(extra) and extra[j][0] < b1:
            mine.append(extra[j])
            j += 1
        if mine or len(part) % 8:
            part = bytearray(part) + bytes(-len(part) % 8)
            for lo, hi in mine:
                set_bits(part, max(lo, b0) - b0, min(hi, b1) - b0, 0)
        w = np.frombuffer(part, dtype="<u8")
        prev = w << np.uint64(1)
        prev[0] |= carry
        prev[1:] |= w[:-1] >> np.uint64(63)
        starts = w & ~prev
        ends = ~w & prev
        total += _popcount(starts)
        ones += _popcount(w)
        if b0 <= last_bit < b1:
            last_set = bool(int(w[(last_bit - b0) >> 6]) >> ((last_bit - b0) & 63) & 1)
        if keep is None or len(kept) < keep or open_at is not None:
            for wi in np.flatnonzero(starts | ends).tolist():
                s, e = int(starts[wi]), int(ends[wi])
                m = s | e
                while m:
                    b = (m & -m).bit_length() - 1
                    pos = b0 + 64 * wi + b
                    if s >> b & 1:
                        if keep is not None and len(kept) >= keep:
                            break
                        open_at = pos
                    elif open_at is not None:
                        kept.append((open_at, pos))
                        open_at = None
                    m &= m - 1
                if keep is not None and len(kept) >= keep and open_at is None:
                    break
        carry = w[-1] >> np.uint64(63)
    if open_at is not None:
        kept.append((open_at, 8 * n))
    k = 1 << log2k
    covered = ones * k - ((last_bit + 1) * k - int(nbytes) if last_set else 0)
    return total, covered, [(lo * k, min(hi * k, int(nbytes))) for lo, hi in kept if lo * k < nbytes]


def ranges_of(bitmap: bytes, log2k: int, nbytes: int) -> List[Tuple[int, int]]:
    """Every ``[lo, hi)`` byte range of a bitmap (scan_bitmap's, none left out)."""
    return scan_bitmap(bitmap, log2k, nbytes, keep=None)[2]


def decode(raw: bytes, layout: Layout, amap: AddrMap, n_warps: int, *,
           ranges_kept: Optional[int] = RANGES_KEPT) -> dict:
    """The run's map, read from the trace buffer: how many warps entered the copy, each buffer's and the
    shared window's read and write ranges (``ranges_kept`` of each, None for all, with every total), and the
    list. Offsets in ``ranges`` are from the buffer's start (the shared window's for shared)."""
    base = layout.addrmap_off
    offs = amap.offsets()
    if len(raw) < base + offs["bytes"]:
        raise SasstraceError("sasstrace_decode", f"the trace buffer holds {len(raw)} bytes, short of the "
                                                 f"address map's end at {base + offs['bytes']}")
    entered = 0
    for w in range(n_warps):
        _lo, _buf, idx, magic = struct.unpack_from("<IIII", raw, layout.status_off + 16 * w)
        entered += magic == STATUS_MAGIC and idx == w
    # every bitmap as a view of the read-back (no copy); the TMA copies' bytes join them as extra bit ranges
    view = memoryview(raw).cast("B")
    maps: Dict[Tuple[str, int], memoryview] = {}
    for j, (r, w, words) in enumerate(offs["buffers"]):
        maps["read", j] = view[base + r: base + r + 4 * words]
        maps["write", j] = view[base + w: base + w + 4 * words]
    r, w, words = offs["shared"]
    maps["read", -1] = view[base + r: base + r + 4 * words]
    maps["write", -1] = view[base + w: base + w + 4 * words]
    extra: Dict[Tuple[str, int], List[Tuple[int, int]]] = {key: [] for key in maps}
    count, tma_count = struct.unpack_from("<II", raw, base)
    entries = []
    for j in range(min(count, amap.list_cap)):
        lo, hi, row, info = struct.unpack_from("<IIII", raw, base + offs["entries"] + LIST_ENTRY_BYTES * j)
        entries.append({"row": row, "address": f"0x{hi << 32 | lo:x}", "bytes": info & 0xFF,
                        "access": ACCESS_NAMES.get(info >> 8 & 3, "?"),
                        "space": "shared" if info >> 12 & 1 else "global"})
    tma = _expand_tma(raw, base, offs, amap, tma_count, extra, entries)

    def side(key: Tuple[str, int], log2k: int, nbytes: int) -> dict:
        total, covered, kept = scan_bitmap(maps[key], log2k, nbytes, ranges_kept, extra[key])
        return {"bytes": covered, "ranges_total": total,
                "ranges": [[f"0x{a:x}", f"0x{b:x}"] for a, b in kept]}

    buffers = []
    for j, b in enumerate(amap.buffers):
        buffers.append({"param": b.param, "name": b.name, "bytes": b.bytes,
                        "read": side(("read", j), amap.log2k, b.bytes),
                        "write": side(("write", j), amap.log2k, b.bytes)})
    shared = {"bytes": amap.shared_bytes, "read": side(("read", -1), 0, amap.shared_bytes),
              "write": side(("write", -1), 0, amap.shared_bytes)}
    return {"k": amap.k, "warps": {"entered": entered, "of": n_warps}, "buffers": buffers, "shared": shared,
            # the TMA copies' accesses in no buffer join the device's under the same cap
            "list": {"count": count + tma["listed"], "kept": len(entries), "cap": amap.list_cap, "entries": entries},
            "tma": tma}


def set_bits(bitmap: bytearray, lo: int, hi: int, log2k: int) -> None:
    """Set the bits of bytes ``[lo, hi)`` in a bitmap with a bit per ``2**log2k`` bytes (a bit is set when any
    of its bytes is touched, so a range rounds outward to whole bits)."""
    if hi <= lo:
        return
    b0, b1 = lo >> log2k, ((hi - 1) >> log2k) + 1
    while b0 < b1 and b0 & 7:
        bitmap[b0 >> 3] |= 1 << (b0 & 7)
        b0 += 1
    if b0 + 8 <= b1:
        full = (b1 - b0) >> 3
        bitmap[b0 >> 3: (b0 >> 3) + full] = b"\xff" * full
        b0 += full << 3
    while b0 < b1:
        bitmap[b0 >> 3] |= 1 << (b0 & 7)
        b0 += 1


def _expand_tma(raw: bytes, base: int, offs: dict, amap: AddrMap, count: int,
                extra: Dict[Tuple[str, int], List[Tuple[int, int]]], listed: List[dict]) -> dict:
    """Each kept TMA entry's copy, as ``extra`` bit ranges of the bitmaps (scan_bitmap's): its global bytes
    in the buffer they fall in (by the pointers the prologue wrote), past every buffer as a ``listed`` entry,
    and its shared tile in shared's. ``listed`` keeps the list's cap (the device's entries come first), and
    ``listed`` in the answer counts every access the copies put there.
    -> ``{count, kept, cap, expanded, listed, not_expanded: {row: {copies, why}}}``; a copy whose map or bytes
    cannot be decoded, of more rows than tensormap.ROWS_LISTED, or past the rows a map walks in all
    (tensormap.ROWS_EXAMINED) is named there, never walked or guessed."""
    out = {"count": count, "kept": min(count, amap.tma_cap), "cap": amap.tma_cap, "expanded": 0, "listed": 0,
           "not_expanded": {}}
    if not count:
        return out
    bases = struct.unpack_from(f"<{len(amap.buffers)}Q", raw, base + offs["bases"]) if amap.buffers else ()
    nwords = _tensormap.words_read(amap.arch)
    rows_left = _tensormap.ROWS_EXAMINED

    def skip(row: int, why: str) -> None:
        e = out["not_expanded"].setdefault(str(row), {"copies": 0, "why": why})
        e["copies"] += 1

    def put(entry: dict) -> None:
        out["listed"] += 1
        if len(listed) < amap.list_cap:
            listed.append(entry)

    for j in range(out["kept"]):
        e = base + offs["tma"] + TMA_ENTRY_BYTES * j
        row, info, mlo, mhi, smem, *coords = struct.unpack_from("<10I", raw, e)
        op, rank = TMA_OPS_BY_CODE.get(info & 3), info >> 4 & 7
        if op is None or not 1 <= rank <= 5:
            skip(row, f"its entry's info word 0x{info:x} names no copy")
            continue
        dec = _tensormap.decode(struct.unpack_from(f"<{nwords}I", raw, e + TMA_WORDS_OFF), amap.arch)
        if "why" in dec:
            skip(row, f"its map at 0x{mhi << 32 | mlo:x}: {dec['why']}")
            continue
        fields = dec["fields"]
        if _tensormap.rows_of(fields) > _tensormap.ROWS_LISTED:
            skip(row, f"a box of {_tensormap.rows_of(fields)} rows, more than the {_tensormap.ROWS_LISTED} a copy "
                      "is expanded by")
            continue
        if _tensormap.rows_examined(fields) > rows_left:
            skip(row, f"past the {_tensormap.ROWS_EXAMINED} rows the map's copies are expanded by in all")
            continue
        rows_left -= _tensormap.rows_examined(fields)
        mv = _tensormap.moved(fields, coords[:rank], op)
        if "why" in mv:
            skip(row, mv["why"])
            continue
        g_access, s_access = TMA_ACCESS[op]
        sides = ("read", "write") if g_access == "read-write" else (g_access,)
        for lo, hi in mv["ranges"]:
            j_buf = next((k for k, (bb, b) in enumerate(zip(bases, amap.buffers)) if bb <= lo and hi <= bb + b.bytes),
                         None)
            if j_buf is None:
                put({"row": row, "address": f"0x{lo:x}", "bytes": hi - lo, "access": g_access, "space": "global",
                     "from": "tma"})
                continue
            a, b = lo - bases[j_buf], hi - bases[j_buf]
            for s in sides:
                extra[s, j_buf].append((a >> amap.log2k, ((b - 1) >> amap.log2k) + 1))
        tile = mv["elements"] * fields["element_bytes"]
        if smem + tile <= amap.shared_bytes:
            extra[s_access, -1].append((smem, smem + tile))
        else:
            put({"row": row, "address": f"0x{smem:x}", "bytes": tile, "access": s_access, "space": "shared",
                 "from": "tma"})
        out["expanded"] += 1
    return out


CSV_HEADER = "kind,buffer,access,lo,hi,bytes,row"


def _csv_cell(text: str) -> str:
    """A buffer's name as one CSV cell: led by a ' where a spreadsheet would read it as a formula, and quoted
    when it holds a comma, a quote or a line break."""
    if text[:1] in ("=", "+", "-", "@"):
        text = "'" + text
    if any(c in text for c in ',"\r\n'):
        text = '"' + text.replace('"', '""') + '"'
    return text


def to_csv(am: dict) -> str:
    """A document's ``addrmap`` as CSV, reads and writes apart: for each buffer and access a ``unique`` line
    (the distinct bytes touched, in ``bytes``) and a ``range`` line for each kept merged range (offsets from
    the buffer's start, the shared window's for ``shared``); a ``listed`` line for each list entry (its
    address); and a ``#`` line for a granularity above a byte and wherever the document kept fewer ranges or
    entries than the run had."""
    lines = [CSV_HEADER]
    if int(am.get("k") or 1) > 1:
        lines.append(f"# a buffer's bits each cover k = {am['k']} bytes: its ranges and unique bytes are exact to "
                     f"{am['k']} bytes (shared memory's to one)")
    for b in am["buffers"] + [{"name": "shared", **am["shared"]}]:
        name = _csv_cell(b["name"])
        for side in ("read", "write"):
            s = b[side]
            lines.append(f"unique,{name},{side},,,{s['bytes']},")
            for lo, hi in s["ranges"]:
                lines.append(f"range,{name},{side},{lo},{hi},{int(hi, 16) - int(lo, 16)},")
            if s["ranges_total"] > len(s["ranges"]):
                lines.append(f"# {name} {side}: the first {len(s['ranges'])} of {s['ranges_total']} ranges")
    lst = am["list"]
    for e in lst["entries"]:
        lines.append(f"listed,{e['space']},{e['access']},{e['address']},,{e['bytes']},{e['row']}")
    if lst["count"] > lst["cap"]:
        lines.append(f"# the list kept the first {lst['cap']} of {lst['count']} accesses in no buffer")
    tma = am.get("tma") or {}
    if tma.get("count", 0) > tma.get("kept", 0):
        lines.append(f"# the map kept the first {tma['kept']} of {tma['count']} TMA copies; the rest are not expanded")
    for r, e in sorted(tma.get("not_expanded", {}).items(), key=lambda kv: int(kv[0])):
        lines.append(f"# row {r}: {e['copies']} TMA copies not expanded: {e['why']}")
    for r, why in sorted(((am.get("rows") or {}).get("unmapped") or {}).items(), key=lambda kv: int(kv[0])):
        lines.append(f"# row {r} not mapped: {why}")
    return "\n".join(lines) + "\n"


def list_info(nbytes: int, access: str, space: str) -> int:
    """A list entry's info word, as the probe writes it: bytes, then the access bits at 8, the space at 12."""
    return (nbytes & 0xFF) | ACCESS_BITS[access] << 8 | SPACE_BITS.get(space, 0) << 12


def spec_of(cubin: bytes, function: str, args_spec: Sequence[dict], launch: dict, readback_bytes: Optional[int],
            names: Optional[Sequence[str]] = None) -> dict:
    """The plan's ``addrmap`` request for a launch: its buffers (:func:`buffers_of`), the block's shared
    window (the reserved bytes, the kernel's static shared bytes and the launch's dynamic ones) and the
    ``room`` the run brings back: the request's ``readback_bytes`` held under what the KernelBox returns, or
    the budget in effect when it names none (abi.readback_total_bytes), the same bytes the run is checked
    against, so the map is planned to fit them."""
    from .. import abi as _abi
    from ..ktime.driver import cubin_io as _cubin_io
    buffers, notes = buffers_of(args_spec, _cubin_io.param_layout(cubin, function), names)
    shared = SHARED_RESERVED + _cubin_io.static_smem_bytes(cubin, function) + int(launch.get("shmem", 0) or 0)
    with _abi.readback_budget(readback_bytes):
        room = _abi.readback_total_bytes()
    return {"buffers": buffers, "shared_bytes": shared, "room": int(room), "notes": notes}


def spec_key(spec: dict) -> dict:
    """:func:`spec_of`'s request as plain JSON, for a build memo's key: every part of it shapes the build (the
    buffers and room set the region and granularity, and the notes become the build's warnings)."""
    return {"buffers": [[b.param, b.cbank, b.bytes, b.name] for b in spec.get("buffers") or ()],
            "shared_bytes": int(spec.get("shared_bytes") or 0), "room": int(spec["room"]),
            "notes": list(spec.get("notes") or ())}


def check_arch(arch: str) -> None:
    if arch not in ARCHES:
        raise SasstraceError(
            "sasstrace_arch",
            f"the address map's rows are spelled for {', '.join(ARCHES)} (a plain address pair and the "
            f"kernel's memory descriptor), not {arch}")

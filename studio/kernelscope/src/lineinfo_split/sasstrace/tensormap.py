"""A CUtensorMap's 128 bytes as its fields, and the global bytes a tiled TMA copy through it moves
(docs/SASS_TRACE.md §3d).

No bit position here is assumed. ``tensormap_layout.json``, measured on a GPU of each arch, is this
module's only source of positions and codes, and an arch it has no layout for decodes nothing.

Each answer is either the decoded value or ``{"why": ...}``, a few words a person reads: a map that cannot be
read or decoded says so, never a guess.
"""
from __future__ import annotations

import functools
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

LAYOUT_FILE = Path(__file__).resolve().parent.parent / "tensormap_layout.json"
MAP_WORDS = 32
# A copy's byte ranges are listed up to this many rows of dim 0 (a 256 x 256 box has 65,536); past it the
# answer keeps the count and the bounds, and says the list stops.
ROWS_LISTED = 1 << 16
# The rows one address map's decode, or one address log's export, examines over all its copies (each row costs
# moved a pass of Python, and a map keeps a range for each): past it the later copies are named, never expanded,
# so a capture of many large boxes cannot hold a serve's memory or time without bound.
ROWS_EXAMINED = 1 << 20
OPS = ("load", "store", "reduce", "prefetch")


@functools.lru_cache(maxsize=None)
def _layouts() -> Dict[str, dict]:
    return json.loads(LAYOUT_FILE.read_text())["archs"]


def layout(arch: str) -> Optional[dict]:
    """The arch's measured layout, or None when none was measured for it."""
    return _layouts().get(arch)


def words_read(arch: str) -> int:
    """How many of the map's leading 32-bit words hold every field the arch's layout decodes (the trace
    records only these), or 0 when no layout was learned for the arch."""
    lay = layout(arch)
    return 0 if lay is None else _words_needed(lay)


def _words_needed(lay: dict) -> int:
    return 1 + max(max(_bits(f["bits"])) for f in lay["fields"].values()) // 32


def _bits(spec: str) -> List[int]:
    """'96..127,224..227' as bit positions, low value bit first."""
    out: List[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("..")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def _take(value: int, bits: Sequence[int]) -> int:
    out = 0
    for k, b in enumerate(bits):
        out |= (value >> b & 1) << k
    return out


def _field(value: int, f: dict) -> int:
    """A numeric field: stored = ((v >> shift) + add) mod 2^width, as measured, so
    v = (stored - add) << shift. Every add measured is -1, a count stored less one, so v runs from 1 to
    2^width: a box dimension's 8 bits holding 255 is 256, not 0. Only a positive add would wrap below
    zero."""
    bits = _bits(f["bits"])
    v = _take(value, bits) - f.get("add", 0)
    if v < 0:
        v += 1 << len(bits)
    return v << f.get("shift", 0)


def _code(value: int, f: dict) -> int:
    return _take(value, _bits(f["bits"]))


def decode(words: Sequence[int], arch: str, lay: Optional[dict] = None) -> dict:
    """``{"fields": {...}}`` from the map's leading little-endian words (all 32, or at least the ones that
    hold a field), or ``{"why": ...}``.

    fields: address (hex), rank, dims, strides (bytes, of dims 1..rank-1), box, element_strides, dtype,
    element_bytes (None for a packed sub-byte type), interleave, swizzle, swizzle_atomicity (the hardware
    code, or None where the arch has no such field), l2_promotion (None where the arch's probe run did not
    learn it), oob_fill. ``lay`` replaces the arch's entry of the layout file."""
    lay = lay or layout(arch)
    if lay is None:
        return {"why": f"no tensor-map layout learned for {arch}"}
    need = _words_needed(lay)
    if not need <= len(words) <= MAP_WORDS:
        return {"why": f"{len(words)} of the map's 32 words were read, and its fields need the first {need}"}
    value = 0
    for k, w in enumerate(words):
        value |= (int(w) & 0xFFFFFFFF) << (32 * k)
    f = lay["fields"]
    rank = _field(value, f["rank"])
    if not 1 <= rank <= 5:
        return {"why": f"its rank field reads {rank}: not a tensor map"}
    codes = lay["codes"]
    names = {"l2_promotion": None}
    for key in ("elemtype", "interleave", "swizzle", "oob_fill", "l2_promotion"):
        if key not in f:
            continue                 # the L2 promotion, where the arch's probe run did not learn it
        c = str(_code(value, f[key]))
        if c not in codes[key]:
            return {"why": f"its {key.replace('_', ' ')} code {c} is not one the probe saw on {arch}"}
        names[key] = codes[key][c]
    dtype = names["elemtype"]
    dims = [_field(value, f[f"global_dim[{i}]"]) for i in range(rank)]
    strides = [_field(value, f[f"global_stride[{i}]"]) for i in range(rank - 1)]
    box = [_field(value, f[f"box_dim[{i}]"]) for i in range(rank)]
    es = [_field(value, f[f"element_stride[{i}]"]) for i in range(rank)]
    atom = f.get("swizzle_atomicity")
    return {"fields": {
        "address": f"0x{_field(value, f['address']):x}", "rank": rank, "dims": dims, "strides": strides,
        "box": box, "element_strides": es, "dtype": dtype["name"], "element_bytes": dtype.get("bytes"),
        "interleave": names["interleave"], "swizzle": names["swizzle"],
        "swizzle_atomicity": None if atom is None else _code(value, atom),
        "l2_promotion": names["l2_promotion"], "oob_fill": names["oob_fill"]}}


def moved(fields: dict, coords: Sequence[int], op: str) -> dict:
    """The global bytes a tiled copy moves: ``{"ranges": [[lo, hi), ...], "bytes", "elements", "outside",
    "pattern"}`` with absolute addresses, or ``{"why": ...}``. ``pattern`` (absent when nothing is in bounds)
    names every byte however many rows the box has: ``{"start", "run", "steps": [[count, step], ...]}``
    covers ``start + sum(k_i * step_i) + t`` for each ``k_i`` below ``count_i`` and ``t`` below ``run``.

    ``coords`` are the row's coordinates, dim 0 first, as signed 32-bit values; ``op`` is one of OPS. A load
    reads the in-bounds elements (the others are filled, ``outside`` counts them), a store or a reduction
    writes only in-bounds elements, and a prefetch brings the in-bounds bytes into L2. Each element of dim i
    sits at ``coords[i] + j * element_strides[i]`` for j below ``ceil(box[i] / element_strides[i])``; past
    dim 0 that is what silicon showed, and dim 0 must have element stride 1."""
    if op not in OPS:
        raise ValueError(f"op {op!r} is not one of {OPS}")
    rank = fields["rank"]
    if len(coords) < rank:
        return {"why": f"{len(coords)} of the copy's {rank} coordinates were read"}
    coords = [c - (1 << 32) if c >= 1 << 31 else c for c in (int(x) for x in coords[:rank])]
    esz = fields["element_bytes"]
    if esz is None:
        return {"why": f"{fields['dtype']} packs elements below a byte: its bytes are not decoded"}
    if fields["interleave"] != "none":
        return {"why": f"interleave {fields['interleave']}: its bytes are not decoded"}
    es = fields["element_strides"]
    if es[0] != 1:
        return {"why": f"an element stride of {es[0]} on dim 0 is not decoded (silicon showed it is no "
                       "plain stride)"}
    if coords[0] * esz % 16:
        return {"why": "dim 0 starts off a 16-byte boundary: such a copy faulted on every GPU tried"}
    if op in ("store", "reduce") and any(c < 0 for c in coords):
        return {"why": "a store starting before the tensor faulted on every GPU tried"}
    dims, box, strides = fields["dims"], fields["box"], fields["strides"]
    base = int(fields["address"], 16)
    counts = [-(-b // s) for b, s in zip(box, es)]
    elements = 1
    for n in counts:
        elements *= n
    lo0, hi0 = max(coords[0], 0), min(coords[0] + counts[0], dims[0])
    # in-bounds elements, dim by dim (each dim has at most 256)
    inside = max(hi0 - lo0, 0)
    for i in range(1, rank):
        inside *= sum(1 for j in range(counts[i]) if 0 <= coords[i] + j * es[i] < dims[i])
    rows = rows_of(fields)
    ranges: List[List[int]] = []
    idx = [0] * rank
    for _ in range(min(rows, ROWS_LISTED) if lo0 < hi0 else 0):
        off, ok = 0, True
        for i in range(1, rank):
            c = coords[i] + idx[i] * es[i]
            ok = ok and 0 <= c < dims[i]
            off += c * strides[i - 1]
        if ok:
            start = base + off + lo0 * esz
            ranges.append([start, start + (hi0 - lo0) * esz])
        for i in range(1, rank):
            idx[i] += 1
            if idx[i] < counts[i]:
                break
            idx[i] = 0
    out = {"ranges": merge_ranges(ranges), "bytes": inside * esz, "elements": elements, "outside": elements - inside}
    if inside:
        # every in-bounds byte as one pattern: a run of dim 0's in-bounds elements, repeated over each higher
        # dim's in-bounds steps, which are consecutive values of j because the coordinate grows with j
        start, steps = base + lo0 * esz, []
        for i in range(1, rank):
            js = [j for j in range(counts[i]) if 0 <= coords[i] + j * es[i] < dims[i]]
            start += (coords[i] + js[0] * es[i]) * strides[i - 1]
            steps.append([len(js), es[i] * strides[i - 1]])
        out["pattern"] = {"start": start, "run": (hi0 - lo0) * esz, "steps": steps}
    if rows > ROWS_LISTED:
        out["listed"] = f"ranges of the first {ROWS_LISTED} of {rows} rows"
    return out


def rows_of(fields: dict) -> int:
    """The rows of dim 0 a tiled copy through ``fields`` moves, in bounds or not: the product of every higher
    dim's element count (:func:`moved`'s ``rows``)."""
    rows = 1
    for b, s in list(zip(fields["box"], fields["element_strides"]))[1:]:
        rows *= -(-b // s)
    return rows


def rows_examined(fields: dict) -> int:
    """The rows :func:`moved` walks for a copy through ``fields``: its rows, up to ROWS_LISTED."""
    return min(rows_of(fields), ROWS_LISTED)


def pattern_ranges(pattern: dict):
    """Every ``(lo, hi)`` of :func:`moved`'s ``pattern``, dim 1 fastest, runs that touch merged: all of a
    copy's bytes however many rows it has, made one at a time."""
    steps = pattern["steps"][::-1]                  # the highest dim outermost
    run, cur = pattern["run"], None
    for ks in itertools.product(*(range(n) for n, _step in steps)):
        lo = pattern["start"] + sum(k * step for k, (_n, step) in zip(ks, steps))
        if cur is not None and cur[1] == lo:
            cur[1] = lo + run
            continue
        if cur is not None:
            yield cur[0], cur[1]
        cur = [lo, lo + run]
    if cur is not None:
        yield cur[0], cur[1]


def merge_ranges(ranges: List[List[int]]) -> List[List[int]]:
    """``[lo, hi)`` ranges sorted, with ranges that overlap or touch joined into one."""
    out: List[List[int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out

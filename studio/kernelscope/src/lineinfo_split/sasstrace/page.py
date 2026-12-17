"""One page of one warp's records, in the shapes every surface hands out: the serve, the CLI and the
kernelbox verb page alike (``page_of``) and differ only in ``encode``'s format (``FORMATS``): the tab's
compact ``columns``, ``rows`` over the lanes that stored, ``csv``, a terminal ``table`` and ``jsonl``.
"""
from __future__ import annotations

import array
import bisect
import ctypes
import io
import json
import operator
import re
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence

from .. import _kscope_native
from ..ktime import wire as _wire
from . import tensormap as _tensormap
from .model import KEEP_FIRST, KIND_NAMES, LANES, READ_CLASS, form_terms

__all__ = ["FORMATS", "AS_FORMATS", "PAGE_DEFAULT", "PAGE_MAX", "page_of", "encode",
           "parse_lanes", "parse_dests", "parse_rows", "parse_ops", "record_filter",
           "word_value", "auto_format", "addresses_csv", "ADDRESSES_CSV_HEADER", "ADDRESSES_CSV_LINES"]

FORMATS = ("columns", "rows", "csv", "table", "jsonl")
# the SASS trace tab's value formats (webui/sasstrace.js fmtValue)
AS_FORMATS = ("auto", "hex", "u32", "i32", "f32", "f16x2", "bf16x2")
PAGE_DEFAULT = 1024
PAGE_MAX = 16384
_DEST = re.compile(r"^(R|UR|P|UP)(\d{1,3})$")
_OP = re.compile(r"^[A-Z0-9_]+(\.[A-Z0-9_]+)*$")
_GUARD_PREFIX = re.compile(r"^@!?U?P\w+\s+")
_SEQ_KEY = operator.attrgetter("seq")
_KIND_CODES: Dict[str, List[int]] = {}
for _code, _kname in KIND_NAMES.items():
    _KIND_CODES.setdefault("R" if _kname == "AR" else _kname, []).append(_code)


def parse_lanes(text: Optional[str]) -> Optional[List[int]]:
    """``"0-7"``, ``"0,5,31"``, ``"all"``/``""``/None -> a lane list, or None for every lane."""
    if text is None:
        return None
    t = str(text).strip().lower()
    if not t or t in ("all", "*"):
        return None
    out: List[int] = []
    for part in t.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if not 0 <= lo <= hi < LANES:
                raise ValueError(f"lane range {p!r} is outside 0..{LANES - 1}")
            out.extend(range(lo, hi + 1))
        else:
            v = int(p)
            if not 0 <= v < LANES:
                raise ValueError(f"lane {p!r} is outside 0..{LANES - 1}")
            out.append(v)
    if not out:
        # "," names no lane, which is not every lane (webui parseLanes refuses it too)
        raise ValueError(f"lane list {text!r} names no lane")
    return sorted(set(out))


def parse_dests(text: Optional[str]) -> Optional[List[str]]:
    """``"R12,UR4,P0"`` -> upper-case destination names, or None for no filter."""
    if text is None:
        return None
    out = []
    for part in str(text).split(","):
        p = part.strip().upper()
        if not p:
            continue
        if not _DEST.match(p):
            raise ValueError(f"destination {part.strip()!r} is not a register: R12, UR4, P0 "
                             "or UP1")
        out.append(p)
    if not out:
        raise ValueError(f"destination list {text!r} names no register")
    return sorted(set(out))


def parse_rows(text: Optional[str]):
    """``"lo:hi"`` (either end may be empty, hi exclusive) -> ``(unit, lo, hi)``: decimal numbers are row
    indices, ``0x`` numbers pcs."""
    if text is None:
        return None
    t = str(text).strip()
    if t.count(":") != 1:
        raise ValueError(f"--rows takes LO:HI (row indices, or 0x pcs), not {text!r}")
    ends = [e.strip() for e in t.split(":")]
    units = {("pc" if e.lower().startswith("0x") else "row") for e in ends if e}
    if not units:
        raise ValueError("--rows needs at least one end: LO:, :HI or LO:HI")
    if len(units) > 1:
        raise ValueError(f"--rows mixes a row index and a pc: {text!r}; use one unit")
    unit = units.pop()
    try:
        lo, hi = (None if not e else int(e, 16 if unit == "pc" else 10) for e in ends)
    except ValueError:
        raise ValueError(f"--rows: {text!r} is not LO:HI numbers") from None
    if (lo is not None and lo < 0) or (lo is not None and hi is not None and not lo < hi):
        raise ValueError(f"--rows {text!r} is empty: LO must be below HI (HI is exclusive)")
    return unit, lo, hi


def parse_ops(text: Optional[str]) -> Optional[List[str]]:
    """``"LDG,STS.128"`` -> opcode prefixes: ``LDG`` keeps every ``LDG.*``."""
    if text is None:
        return None
    out = []
    for part in str(text).split(","):
        p = part.strip().upper()
        if not p:
            continue
        if not _OP.match(p):
            raise ValueError(f"opcode {part.strip()!r} is not a SASS opcode spelling "
                             "(LDG, LDG.E.128, FFMA)")
        out.append(p)
    if not out:
        raise ValueError(f"opcode list {text!r} names no opcode")
    return out


def _opcode(sass: Optional[str]) -> str:
    """The row's opcode with its modifiers, its guard dropped."""
    t = _GUARD_PREFIX.sub("", str(sass or "").strip())
    return t.split(None, 1)[0].upper() if t else ""


def record_filter(doc: Optional[dict], dests=None, rows=None,
                  ops=None) -> Optional[Callable[[Any], bool]]:
    """A predicate over decoded records from the parsed filters, all of which must hold; None without
    filters."""
    if dests is None and rows is None and ops is None:
        return None
    meta = _row_meta(doc)
    want_pairs = None
    if dests is not None:
        want_pairs = set()
        for d in dests:
            m = _DEST.match(d)
            if m:
                cls_name, reg_num = m.group(1), int(m.group(2))
                for kc in _KIND_CODES.get(cls_name, ()):
                    want_pairs.add((kc, reg_num))
                want_pairs.add((cls_name, reg_num))
                if cls_name == "R":
                    want_pairs.add(("AR", reg_num))
    ar_kind = next((k for k, v in KIND_NAMES.items() if v == "AR"), -1)
    row_ok: Optional[Dict[int, bool]] = None
    ar_waits: Optional[Dict[tuple, int]] = None
    if rows is not None:
        unit, lo, hi = rows

        def _in_range(v) -> bool:
            return isinstance(v, int) and (lo is None or v >= lo) and (hi is None or v < hi)
        if unit == "row":
            row_ok = {}
        else:
            row_ok = {idx: _in_range(m.get("pc")) for idx, m in meta.items()}
        ar_waits = {}
        key_name = "wait" if unit == "row" else "wait_pc"
        for idx, m in meta.items():
            for sl in m.get("slots") or ():
                if sl.get("kind") == "AR" and "reg" in sl and (idx, sl["reg"]) not in ar_waits:
                    ar_waits[(idx, sl["reg"])] = _in_range(sl.get(key_name))
    op_ok: Optional[Dict[int, bool]] = None
    if ops is not None:
        op_set = set(ops)
        op_prefixes = tuple(o + "." for o in ops)
        op_ok = {}
        for idx, m in meta.items():
            op = _opcode(m.get("sass"))
            op_ok[idx] = bool(op) and (op in op_set or op.startswith(op_prefixes))

    def keep(r) -> bool:
        r_kind = getattr(r, "kind", None)
        if r_kind is None:
            r_kind = r.kind_name
        if want_pairs is not None and (r_kind, r.reg) not in want_pairs:
            return False
        if rows is not None:
            row = r.row
            if rows[0] == "row":
                hit = row_ok.get(row)
                if hit is None:
                    hit = (rows[1] is None or row >= rows[1]) and (rows[2] is None or row < rows[2])
                    row_ok[row] = hit
            else:
                hit = row_ok.get(row, False)
            if not hit and not ((r_kind == ar_kind or r_kind == "AR") and ar_waits.get((row, r.reg), False)):
                return False
        if op_ok is not None and not op_ok.get(r.row, False):
            return False
        return True
    return keep


_FTY = {"F64": "f64", "F32": "f32", "TF32": "f32", "F16": "f16x2", "BF16": "bf16x2"}


def _int_ty(toks, wide: bool) -> str:
    return ("u" if any(re.match(r"^U(8|16|32|64)$", p) for p in toks) else "i") + ("64" if wide else "32")


def _op_type(op: str, text: str = "") -> str:
    """webui/sasstrace.js opType: the type an opcode writes (f32, f16x2, bf16x2, f64, i32, u32, i64, u64),
    or "" for an op that moves bits without one (MOV, SEL, SHFL, a plain load, HFMA2 Rd, -RZ, RZ, imm:
    the compiler's move of a constant). ``text`` is the row without its guard."""
    parts = op.split(".")
    root = parts[0]
    if root == "HFMA2" and re.match(r"^\S+\s+[^,]+,\s*-?RZ\s*,\s*-?RZ\s*,", text):
        return ""
    if re.search(r"MMA$", root):
        ty = next((p for p in parts[1:] if re.match(
            r"^(F64|F32|TF32|F16|BF16|S32|U32|S8|U8|S4|U4)$", p)), None)
        return (_FTY.get(ty) or "i32") if ty else ("f64" if root == "DMMA" else "")
    if re.match(r"^(F2I|F2IP|I2I|I2IP)$", root):
        d = next((p for p in parts[1:] if re.match(r"^[SU](8|16|32|64)$", p)), "")
        return _int_ty([d], d.endswith("64"))
    if re.match(r"^(F2F|F2FP|I2F|I2FP|D2F)$", root):
        if any(re.match(r"^E\dM\d$", p) for p in parts):
            return ""
        ty = next((_FTY[p] for p in parts[1:] if p in _FTY), None)
        return ty or ("f16x2" if root == "F2FP" else "f32")
    if "BF16" in op:
        return "bf16x2"
    if re.match(r"^(H[A-Z0-9]+2|HSET)", root):
        return "f32" if "F32" in parts else "f16x2"
    if re.match(r"^D(ADD|MUL|FMA|MNMX|SETP?|RND)$", root):
        return "f64"
    if re.match(r"^(FLO|FSET)$", root) and "BF" not in parts:
        return _int_ty(parts, False)
    if re.match(r"^(F[A-Z0-9]*|MUFU)$", root):
        return "f64" if "F64" in parts else "f32"
    if re.match(r"^U[A-Z]", root):
        return _op_type(op[1:], text)
    if root == "IMAD" and "MOV" in parts:
        return ""
    if root == "CS2R":
        return "u32" if "32" in parts else "u64"
    if re.match(r"^(I[A-Z0-9]*|LOP3?|SHF|SHL|SHR|LEA|BMSK|BREV|POPC|SGXT|S2R|S2UR|VIADD\w*|"
                r"VIMNMX\w*|P2R|VOTE|MATCH|REDUX|LEPC)$", root):
        return _int_ty(parts, "WIDE" in parts or "64" in parts)
    if re.match(r"^(LD[A-Z]*|ATOM[A-Z]*)$", root):
        if any(re.match(r"^[SU](8|16)$", p) for p in parts):
            return _int_ty(parts, False)
        if root.startswith("ATOM") and any(
                re.match(r"^(ADD|MIN|MAX|INC|DEC|AND|OR|XOR)$", p) for p in parts):
            return next((_FTY[p] for p in parts if p in _FTY), None) or _int_ty(parts, "64" in parts)
    return ""


def auto_format(sass: Optional[str]) -> str:
    """The format ``auto`` picks by opcode alone, as webui/sasstrace.js autoFormat does: what the op writes
    when a word format can say it (an MMA its accumulator, a conversion its first type), else hex. The tab
    types further (a reader, a load's C++ type, 64-bit pairs, integers in decimal)."""
    t = re.sub(r"^@!?U?P\w+\s+", "", str(sass or "").strip())
    ty = _op_type(t.split()[0] if t.split() else "", t)
    return ty if ty in ("f32", "f16x2", "bf16x2") else "hex"


def _shortest(value: float, same) -> str:
    """The shortest decimal that reads back as the same value in its own precision; JavaScript's words for
    non-finite values."""
    if value != value:
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "Infinity" if value > 0 else "-Infinity"
    for p in range(1, 18):
        s = f"{value:.{p}g}"
        try:
            if same(float(s)):
                return s
        except (OverflowError, struct.error):
            continue
    return repr(value)


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bf16_of(x: float) -> int:
    """f32 -> bf16 bits, round to nearest even (torch's conversion)."""
    u = _f32_bits(x)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _f32_text(w: int) -> str:
    v = struct.unpack("<f", struct.pack("<I", w))[0]
    return _shortest(v, lambda x: _f32_bits(x) == w)


def _f16_text(h: int) -> str:
    v = struct.unpack("<e", struct.pack("<H", h))[0]

    def same(x):
        try:
            return struct.unpack("<H", struct.pack("<e", x))[0] == h
        except OverflowError:
            return False
    return _shortest(v, same)


def _bf16_text(h: int) -> str:
    v = struct.unpack("<f", struct.pack("<I", h << 16))[0]
    return _shortest(v, lambda x: _bf16_of(x) == h)


def _json_num(text: str):
    return text if text in ("NaN", "Infinity", "-Infinity") else float(text)


_FMT_CODES = {"hex": 0, "u32": 1, "i32": 2, "f32": 3, "f16x2": 4, "bf16x2": 5}


def _word_value_py(word: int, fmt: str, *, as_json: bool):
    """One 32-bit word under ``fmt``: a JSON value (``as_json``) or a table or csv cell's text."""
    w = word & 0xFFFFFFFF
    if fmt == "u32":
        return w if as_json else str(w)
    if fmt == "i32":
        v = w - (1 << 32) if w & 0x80000000 else w
        return v if as_json else str(v)
    if fmt == "f32":
        t = _f32_text(w)
        return _json_num(t) if as_json else t
    if fmt in ("f16x2", "bf16x2"):
        f = _f16_text if fmt == "f16x2" else _bf16_text
        lo, hi = f(w & 0xFFFF), f(w >> 16)
        return [_json_num(lo), _json_num(hi)] if as_json else f"{lo} {hi}"
    return f"0x{w:08x}"


def _format_words_native(words: Sequence[int], fmt: str, *, as_json: bool) -> list:
    if not words:
        return []
    lib = _kscope_native.library()
    code = _FMT_CODES.get(fmt, 0)
    arr = array.array("I", (w & 0xFFFFFFFF for w in words))
    ptr = (ctypes.c_uint32 * len(arr)).from_buffer(arr)
    h = _kscope_native.Handle(lib.ks_fmt_free)
    try:
        lib.ks_format_lanes(ptr, len(arr), code, h.ref)
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_format_lanes returned no handle")
        s = lib.ks_fmt_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_format_lanes failed (status {s.status})")
        offs = struct.unpack(f"<{s.offs_len}I", ctypes.string_at(s.offs_ptr, s.offs_len * 4))
        data = ctypes.string_at(s.data_ptr, s.data_len).decode("ascii") if s.data_len else ""
        if code in (4, 5):  # f16x2, bf16x2
            out = []
            for k in range(len(arr)):
                lo = data[offs[2 * k]:offs[2 * k + 1]]
                hi = data[offs[2 * k + 1]:offs[2 * k + 2]]
                if as_json:
                    out.append([_json_num(lo), _json_num(hi)])
                else:
                    out.append(f"{lo} {hi}")
            return out
        if code == 3:  # f32
            if as_json:
                return [_json_num(data[offs[k]:offs[k + 1]]) for k in range(len(arr))]
            return [data[offs[k]:offs[k + 1]] for k in range(len(arr))]
        if code == 1:  # u32
            return [w & 0xFFFFFFFF for w in words] if as_json else [data[offs[k]:offs[k + 1]] for k in range(len(arr))]
        if code == 2:  # i32
            if as_json:
                return [((w & 0xFFFFFFFF) - (1 << 32) if w & 0x80000000 else w & 0xFFFFFFFF) for w in words]
            return [data[offs[k]:offs[k + 1]] for k in range(len(arr))]
        return [data[offs[k]:offs[k + 1]] for k in range(len(arr))]
    finally:
        h.free()


def _diff_word_val(a, b) -> Optional[str]:
    if a == b:
        return None
    return f"word_value differs: py={a!r} vs nat={b!r}"


def word_value(word: int, fmt: str, *, as_json: bool):
    """One 32-bit word under ``fmt``: a JSON value (``as_json``) or a table or csv cell's text."""
    if fmt not in ("f32", "f16x2", "bf16x2"):
        return _word_value_py(word, fmt, as_json=as_json)
    return _kscope_native.run(
        "page.word_value",
        lambda: _word_value_py(word, fmt, as_json=as_json),
        lambda: _format_words_native((word,), fmt, as_json=as_json)[0],
        _diff_word_val,
    )


# a read record's kind name -> the register class it holds
READ_KIND_CLASS = {KIND_NAMES[k]: c for k, c in READ_CLASS.items()}


def _read_rows(doc: Optional[dict]) -> Dict[int, tuple]:
    """``{row: (read names in record order, address form or None, TMA form or None)}`` from the document's
    row table. A TMA row's map record is named ``map``."""
    out: Dict[int, tuple] = {}
    for r in (doc or {}).get("rows") or ():
        names = ["map" if s.get("kind") == "map" else f"{READ_KIND_CLASS[s['kind']]}{s['reg']}"
                 for s in r.get("slots") or () if s.get("kind") in READ_KIND_CLASS or s.get("kind") == "map"]
        if names and "idx" in r:
            out[int(r["idx"])] = (names, r.get("address"), r.get("tma"))
    return out


def _read_name(r) -> Optional[str]:
    if r.kind_name == "map":
        return "map"
    cls = READ_KIND_CLASS.get(r.kind_name)
    return None if cls is None else f"{cls}{r.reg}"


def _execution(recs: Sequence[Any], k: int, order: Sequence[str]) -> Dict[str, Any]:
    """The read records of one execution of ``recs[k]``'s row, by register name: the run of records around
    ``k`` with consecutive counts, the same row, and names in the row's read order. Two executions of a
    row back to back (a loop of one store) split where the order starts again."""
    pos = {n: i for i, n in enumerate(order)}
    r0 = recs[k]

    def same(a, b) -> bool:
        na, nb = _read_name(a), _read_name(b)
        return (na in pos and nb in pos and a.row == b.row == r0.row and b.seq == a.seq + 1
                and pos[na] < pos[nb])
    lo = k
    while lo > 0 and same(recs[lo - 1], recs[lo]):
        lo -= 1
    hi = k
    while hi + 1 < len(recs) and same(recs[hi], recs[hi + 1]):
        hi += 1
    return {_read_name(r): r for r in recs[lo:hi + 1]}


_terms = form_terms


def lane_address(form: dict, held: Dict[str, Any], lane: int) -> Optional[int]:
    """One lane's effective address under ``form`` (slots.address_form) from the read records ``held``, or
    None when the lane did not run the row or a register is missing. A wide sum (a pair is high << 32 | low,
    a single register zero-extended) wraps at 2^64; a window sum at 2^32, as the hardware forms them."""
    if lane >= int(form.get("lanes") or LANES):
        return None                       # LDSM/STSM .x1 and .2: only lanes 0..7 and 0..15 give an address
    bit = 1 << lane
    regs = form.get("regs") or []
    if any(n not in held for n in regs):
        return None
    for n in regs:
        r = held[n]
        if not (r.mask & bit and r.stored & bit):
            return None
    pred = form.get("pred")
    if pred and bool(held[pred["reg"]].lanes[lane] >> lane & 1) == bool(pred["neg"]):
        return None                       # LDGSTS: this lane's predicate says its source is not read
    total = int(form.get("imm") or 0)
    for t in _terms(form):
        total += (held[t[1]].lanes[lane] << 32 | held[t[0]].lanes[lane]) if len(t) == 2 else held[t[0]].lanes[lane]
    return total & (0xFFFFFFFFFFFFFFFF if form.get("wide") else 0xFFFFFFFF)


def _addresses(wt, recs: Sequence[Any], sel: Sequence[int], doc: Optional[dict]) -> Dict[int, dict]:
    """``{seq: {space, operand, lanes, access?, pair?}}`` for each page record that holds the first register
    of one of its row's exact address forms (a row with two addresses has two): each shown lane's address as
    a hex string (64 bits do not survive a JSON number), null where the lane did not run the row. ``pair``
    false says the next record is no high half of the address (docs/SASS_TRACE.md §3b)."""
    reads = _read_rows(doc)
    want = []
    for r in recs:
        entry = reads.get(r.row)
        if entry is not None and entry[1]:
            for form in [entry[1], *(entry[1].get("more") or ())]:
                regs = form.get("regs")
                if regs and _read_name(r) == regs[0]:
                    want.append((r, entry[0], form))
    if not want:
        return {}
    every = wt.records
    out: Dict[int, dict] = {}
    for r, order, form in want:
        k = bisect.bisect_left(every, r.seq, key=_SEQ_KEY)
        if k >= len(every) or every[k].seq != r.seq:
            continue
        held = _execution(every, k, order)
        lanes = []
        for lane in sel:
            a = lane_address(form, held, lane)
            lanes.append(None if a is None else f"0x{a:x}")
        if any(a is not None for a in lanes):
            out[r.seq] = {"space": form.get("space"), "operand": form.get("operand"), "lanes": lanes,
                          **({"access": form["access"]} if form.get("access") else {}),
                          **({"pair": False} if form.get("wide") and len(_terms(form)[0]) != 2 else {})}
    return out


# a page shows a TMA copy's first byte ranges; the count says how many there are
TMA_RANGES_SHOWN = 16


def _first_lane(r) -> Optional[int]:
    both = r.mask & r.stored
    return (both & -both).bit_length() - 1 if both else None


def _tma_copy(form: dict, held: Dict[str, Any], arch: Optional[str], rows_left: Optional[int] = None,
              whole: bool = False) -> tuple:
    """One execution of a TMA row -> ``(out, moved)``: ``out`` holds its op, coordinates and map fields, or
    a ``why``; ``moved`` is tensormap.moved's answer when the bytes are known, else None. A copy whose walk
    (tensormap.rows_examined) is more than ``rows_left`` rows is not walked: ``out`` says ``unwalked``. With
    ``whole``, neither is a copy of more rows than tensormap.ROWS_LISTED, whose rows moved would not all list."""
    rec = held.get("map")
    n = _tensormap.words_read(arch or "")
    if rec is None or not n:
        return {"why": "its map was not recorded"}, None
    if (rec.stored & ((1 << n) - 1)) != (1 << n) - 1:
        return {"why": f"the map record holds {bin(rec.stored & ((1 << n) - 1)).count('1')} of the {n} "
                       "words its fields need"}, None
    coords = []
    for name in form["coords"]:
        c = held.get(name)
        lane = None if c is None else _first_lane(c)
        if lane is None:
            return {"why": f"its coordinate {name} was not recorded"}, None
        v = c.lanes[lane] & 0xFFFFFFFF
        coords.append(v - (1 << 32) if v >= 1 << 31 else v)
    dec = _tensormap.decode(list(rec.lanes[:n]), arch)
    if "why" in dec:
        return {"op": form["op"], "coords": coords, "why": dec["why"]}, None
    fields = dec["fields"]
    out: Dict[str, Any] = {"op": form["op"], "coords": coords}
    if form.get("im2col"):
        out["fields"] = {k: v for k, v in fields.items() if k != "box"}
        out["why"] = "an im2col copy: its pixel box is not decoded"
        return out, None
    out["fields"] = fields
    if (rows_left is not None and _tensormap.rows_examined(fields) > rows_left) \
            or (whole and _tensormap.rows_of(fields) > _tensormap.ROWS_LISTED):
        out["unwalked"] = True
        return out, None
    mv = _tensormap.moved(fields, coords, form["op"])
    if "why" in mv:
        out["why"] = mv["why"]
        return out, None
    return out, mv


def tma_moved(form: dict, held: Dict[str, Any], arch: Optional[str], rows_left: Optional[int] = None) -> dict:
    """One execution of a TMA row (docs/SASS_TRACE.md §3d): its map's fields and the global bytes it moved,
    from its map record and its coordinates' read records (``held``, by name), else ``{"why": ...}``.
    ``ranges`` are ``[lo, hi)`` hex strings, the first TMA_RANGES_SHOWN of ``ranges_total``; ``pattern``
    (tensormap.moved, its start in hex) names every byte. A copy whose walk is more than ``rows_left`` rows
    is not walked, and its ``why`` says so."""
    out, mv = _tma_copy(form, held, arch, rows_left=rows_left)
    if out.pop("unwalked", False):
        out["why"] = (f"past the {_tensormap.ROWS_EXAMINED} rows a page's TMA copies are walked by in all: "
                      "a smaller page names it")
        return out
    if mv is None:
        return out
    out.update({"bytes": mv["bytes"], "elements": mv["elements"], "outside": mv["outside"],
                "ranges_total": len(mv["ranges"]),
                "ranges": [[f"0x{lo:x}", f"0x{hi:x}"] for lo, hi in mv["ranges"][:TMA_RANGES_SHOWN]],
                **({"listed": mv["listed"]} if "listed" in mv else {})})
    if "pattern" in mv:
        p = mv["pattern"]
        out["pattern"] = {"start": f"0x{p['start']:x}", "run": p["run"], "steps": p["steps"]}
    return out


def _tma(wt, recs: Sequence[Any], doc: Optional[dict]) -> Dict[int, dict]:
    """``{seq: tma_moved(...)}`` for each page record that is a TMA row's map record. The page walks at most
    tensormap.ROWS_EXAMINED rows over all its copies, because it is read in the serve's own process."""
    reads = _read_rows(doc)
    out: Dict[int, dict] = {}
    every = wt.records
    rows_left = _tensormap.ROWS_EXAMINED
    for r in recs:
        entry = reads.get(r.row)
        if r.kind_name != "map" or entry is None or not entry[2]:
            continue
        k = bisect.bisect_left(every, r.seq, key=_SEQ_KEY)
        if k < len(every) and every[k].seq == r.seq:
            got = tma_moved(entry[2], _execution(every, k, entry[0]), (doc or {}).get("arch"), rows_left=rows_left)
            if "bytes" in got:                  # moved walked its rows
                rows_left -= _tensormap.rows_examined(got["fields"])
            out[r.seq] = got
    return out


# The address log's export (docs/SASS_TRACE.md §3f): one line a lane a memory row ran, or a TMA copy's range
ADDRESSES_CSV_HEADER = "warp,seq,row,pc,lane,space,access,address,bytes"
ADDRESSES_CSV_LINES = 1_000_000


def _size_of(form: dict, held: Dict[str, Any], lane: int, sass: str) -> Optional[int]:
    """The bytes one lane's address names: a bulk row's count (an immediate, or its register's value), else
    the row's width (slots.access_bytes)."""
    size = form.get("size")
    if isinstance(size, int):
        return size
    if isinstance(size, str):
        r = held.get(size)
        return None if r is None or not r.stored >> lane & 1 else r.lanes[lane] & 0xFFFFFFFF
    from .slots import access_bytes
    return access_bytes(sass)


def addresses_csv(decoded, doc: dict, cap: int = ADDRESSES_CSV_LINES, *,
                  keep: Optional[Callable[[Any], bool]] = None, warp: Optional[int] = None,
                  lanes: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Every address the capture recorded, one line a lane a memory row ran (its exact form's address), and for
    a TMA copy one line a global range it moved and one for its shared tile, by warp and record order ->
    ``{"csv", "lines", "past_cap", "lost"}``; past ``cap`` lines the rest are counted, and a last ``#`` line
    says how many. A row with no exact form has no line: its registers are on the page, and the document's
    ``rows`` say why. A TMA copy whose bytes cannot be named has none either, and a ``#`` line counts those
    copies with the first one's reason. A copy's ranges are walked a row at a time, so the work is bounded too:
    a copy of more than tensormap.ROWS_LISTED rows is not walked, nor any copy once the cap is reached or past
    the tensormap.ROWS_EXAMINED rows the export walks in all, and a ``#`` line counts those copies
    (``past_cap`` counts every line past the cap, a walked copy's included). ``#`` lines also count the memory
    rows that record nothing (the document's ``reads.unlogged``, a constant address among them), the TMA rows
    whose maps are not read (``reads.map_notes``) and the
    records the rings did not keep (``lost``). The cut, as a
    page's: ``keep`` (:func:`record_filter`'s rows and opcodes), one ``warp``, and ``lanes`` (a TMA copy's
    lines are its issuing lane's)."""
    from .addrmap import TMA_ACCESS
    from .slots import tma_tile
    reads, arch = _read_rows(doc), doc.get("arch")
    meta = {int(r["idx"]): r for r in doc.get("rows") or () if "idx" in r}
    sel = range(LANES) if lanes is None else sorted(set(lanes))
    out = io.StringIO()
    out.write(ADDRESSES_CSV_HEADER + "\n")
    lines = past = unnamed = unwalked = 0
    unnamed_why = None
    rows_left = _tensormap.ROWS_EXAMINED
    # a TMA row whose map is not read has no copy to list: the document's reads.map_notes say why (the held kit
    # reads no map, and an arch with no learned layout none either). Counted as the cut keeps its records.
    map_notes = (doc.get("reads") or {}).get("map_notes") or {}
    unread_rows: set = set()

    def line(*cells) -> None:
        nonlocal lines, past
        if lines < cap:
            out.write(",".join("" if c is None else str(c) for c in cells) + "\n")
            lines += 1
        else:
            past += 1
    lost = 0
    for wt in decoded.warps:
        if warp is not None and wt.warp != warp:
            continue
        lost += wt.lost
        every = wt.records
        for k, r in enumerate(every):
            entry = reads.get(r.row)
            if entry is None or (keep is not None and not keep(r)):
                continue
            if str(r.row) in map_notes:
                unread_rows.add(r.row)
            m = meta.get(r.row, {})
            pc, sass = f"0x{int(m.get('pc', 0)):x}", m.get("sass") or ""
            if r.kind_name == "map" and entry[2]:
                issuer = _first_lane(r)
                if issuer not in sel:
                    continue
                held = _execution(every, k, entry[0])
                # a copy costs its rows twice, as moved walks them and the ranges below walk them again; past
                # the cap no copy is walked, as it has no line to write
                info, mv = _tma_copy(entry[2], held, arch, rows_left=rows_left // 2 if lines < cap else 0, whole=True)
                if info.get("unwalked"):
                    unwalked += 1
                    continue
                if mv is None:
                    unnamed += 1
                    unnamed_why = unnamed_why or f"row {r.row}: {info.get('why')}"
                    continue
                rows_left -= 2 * _tensormap.rows_examined(info["fields"])
                g_access, s_access = TMA_ACCESS.get(info["op"], ("prefetch", None))
                for lo, hi in _tensormap.pattern_ranges(mv["pattern"]) if "pattern" in mv else ():
                    line(wt.warp, r.seq, r.row, pc, issuer, "global", g_access, f"0x{lo:x}", hi - lo)
                if s_access is not None:
                    # the whole tile, as the map sets it: a load fills the elements outside the tensor too
                    tile = held.get(tma_tile(entry[2]))
                    t_lane = None if tile is None else _first_lane(tile)
                    if t_lane is None:
                        unnamed += 1
                        unnamed_why = unnamed_why or f"row {r.row}: its shared tile's address was not recorded"
                    else:
                        line(wt.warp, r.seq, r.row, pc, issuer, "shared", s_access,
                             f"0x{tile.lanes[t_lane] & 0xFFFFFFFF:x}",
                             mv["elements"] * info["fields"]["element_bytes"])
                continue
            for form in ([entry[1], *(entry[1].get("more") or ())] if entry[1] else ()):
                regs = form.get("regs")
                if not regs or _read_name(r) != regs[0]:
                    continue
                held = _execution(every, k, entry[0])
                for lane in sel:
                    a = lane_address(form, held, lane)
                    if a is not None:
                        line(wt.warp, r.seq, r.row, pc, lane, form.get("space"), form.get("access"), f"0x{a:x}",
                             _size_of(form, held, lane, sass))
    if unnamed:
        out.write(f"# {unnamed} TMA copies or tiles with no line; the first, {unnamed_why}\n")
    if unwalked:
        out.write(f"# {unwalked} TMA copies not listed: past the cap, past the {_tensormap.ROWS_EXAMINED} rows "
                  f"the export walks in all, or of more than {_tensormap.ROWS_LISTED} rows each\n")
    if unread_rows:
        first = min(unread_rows)
        out.write(f"# {len(unread_rows)} TMA rows have no line, as their maps are not read; the first, row {first}: "
                  f"{map_notes[str(first)]}\n")
    # what the capture holds no line of
    unlogged = (doc.get("reads") or {}).get("unlogged")
    if unlogged:
        out.write(f"# {unlogged['rows']} memory rows record nothing in the log, so their executions have no "
                  f"line; the first, {unlogged['first']}\n")
    if lost:
        keep = (doc.get("ring") or {}).get("keep") or "first"
        out.write(f"# {lost} records the rings did not keep (keep {keep}), so their executions have no line\n")
    if past:
        out.write(f"# {past} more lines past the cap of {cap}\n")
    return {"csv": out.getvalue(), "lines": lines, "past_cap": past, "lost": lost}


def page_of(decoded, warp: Optional[int], lanes: Optional[Sequence[int]],
            offset: int = 0, limit: int = PAGE_DEFAULT,
            keep: Optional[Callable[[Any], bool]] = None,
            doc: Optional[dict] = None) -> Dict[str, Any]:
    """The page as plain rows. ``warp`` None means the first warp that took the traced path; ``keep``
    narrows the records before the page is cut, and the page says how many ``matched``. ``doc`` (the
    capture's document) lets a read record of a memory row carry ``addr``, each shown lane's address."""
    if offset < 0 or not 0 <= limit <= PAGE_MAX:
        raise ValueError(f"offset must be >= 0 and limit 0..{PAGE_MAX} "
                         f"(got {offset}, {limit})")
    ws = decoded.warps
    if warp is None:
        wt = next((w for w in ws if w.seen), ws[0] if ws else None)
    else:
        wt = next((w for w in ws if w.warp == warp), None)
    if wt is None:
        return {"warp": warp, "seen": False, "lanes": [], "offset": offset, "limit": limit,
                "count": 0, "total": 0, "written": 0, "lost": 0, "notes": [], "records": []}
    sel = list(range(LANES)) if not lanes else [l for l in lanes if 0 <= l < LANES]
    held = wt.records if keep is None else [r for r in wt.records if keep(r)]
    recs = held[offset:offset + limit]
    addrs = _addresses(wt, recs, sel, doc) if doc else {}
    tmas = _tma(wt, recs, doc) if doc else {}
    all_lanes = not lanes and len(sel) == LANES
    rows = [{"seq": r.seq, "row": r.row, "reg": r.reg, "kind": r.kind_name,
             "mask": r.mask, "stored": r.stored,
             "lanes": list(r.lanes) if all_lanes else [r.lanes[l] for l in sel],
             **({"addr": addrs[r.seq]} if r.seq in addrs else {}),
             **({"tma": tmas[r.seq]} if r.seq in tmas else {})} for r in recs]
    out = {"warp": wt.warp, "seen": wt.seen, "lanes": sel, "offset": offset,
           "limit": limit, "count": len(rows), "total": len(wt.records),
           "written": wt.total, "lost": wt.lost, "notes": list(wt.notes),
           "records": rows}
    if getattr(decoded, "keep", None) == KEEP_FIRST:
        # docs/SASS_TRACE.md §2: the ring kept the first records and dropped `lost` later ones; the
        # newest of those (the ring's last slot) names where the warp got to
        out["keep"] = KEEP_FIRST
        if wt.tail is not None:
            out["newest"] = {"seq": wt.tail.seq, "row": wt.tail.row, "reg": wt.tail.reg,
                             "kind": wt.tail.kind_name}
    if keep is not None:
        out["matched"] = len(held)
    return out


def _row_meta(doc: Optional[dict]) -> Dict[int, dict]:
    if not doc:
        return {}
    return {int(r["idx"]): r for r in doc.get("rows", []) if "idx" in r}


def _dest(r: dict) -> str:
    """The record's register; an AR record reads ``R24@wait`` (docs/SASS_TRACE.md §3a) and a read record
    ``R2@before``, the value before its row ran (§3b)."""
    k = r.get("kind")
    if k == "AR":
        return f"R{r['reg']}@wait"
    if k in READ_KIND_CLASS:
        return f"{READ_KIND_CLASS[k]}{r['reg']}@before"
    if k == "map":
        return "map@before"
    return f"{k}{r['reg']}" if k in ("R", "P", "UR", "UP") else str(k or "")


def _tma_text(r: dict) -> str:
    """A TMA copy's bytes in a few words for the text forms (§3d), or why they are not named."""
    t = r.get("tma")
    if not t:
        return ""
    if "bytes" not in t:
        return f"{t.get('op', 'tma')}: {t.get('why', '')}"
    # the span from the pattern, which names every in-bounds byte, not from the ranges shown (the first
    # TMA_RANGES_SHOWN): the copy's first byte to its last
    p = t.get("pattern")
    if p:
        lo = int(p["start"], 16)
        span = f"0x{lo:x}..0x{lo + sum((n - 1) * step for n, step in p['steps']) + p['run']:x}"
    else:
        span = "no in-bounds byte"
    return (f"{t['op']} {t['bytes']} B in {t['ranges_total']} range(s), {span}"
            + (f", {t['outside']} element(s) outside the tensor" if t.get("outside") else "")
            + (f", {t['listed']}" if t.get("listed") else ""))


def _addr_text(r: dict, lanes: List[int], shown: Sequence[int]) -> str:
    """A record's addresses for the text forms: one address when every shown lane that ran holds it, else
    each lane's (``-`` where the lane did not run the row)."""
    a = r.get("addr")
    if not a:
        return ""
    by = dict(zip(lanes, a.get("lanes") or []))
    vals = [by.get(l) for l in shown]
    got = [v for v in vals if v is not None]
    if got and all(v == got[0] for v in got):
        return f"{a.get('space')} {got[0]}"
    return f"{a.get('space')} " + " ".join(v or "-" for v in vals)


def _wait_note(r: dict, m: dict) -> Optional[str]:
    if r.get("kind") != "AR":
        return None
    for s in m.get("slots") or ():
        if s.get("kind") == "AR" and s.get("reg") == r.get("reg"):
            return s.get("note")
    return None


def _lane_values(r: dict, lanes: List[int], fmt: Optional[str], sass, *, as_json: bool):
    """``(format, {lane: value})`` over the stored lanes; only R/UR words are formatted. ``auto`` names
    the type an opcode WRITES, so a read record (§3b) shows hex under it: its sources can be another type
    (an F2I reads a float, an LDG an address)."""
    stored = {l: w for l, w in zip(lanes, r["lanes"]) if (r["stored"] >> l) & 1}
    if fmt is None or r.get("kind") not in ("R", "UR", "AR", "inR", "inUR"):
        return None, stored
    f = ("hex" if r.get("kind") in READ_KIND_CLASS else auto_format(sass)) if fmt == "auto" else fmt
    if f in ("f32", "f16x2", "bf16x2") and len(stored) > 1:
        lane_keys = list(stored.keys())
        lane_words = list(stored.values())
        vals = _kscope_native.run(
            "page._lane_values",
            lambda: [_word_value_py(w, f, as_json=as_json) for w in lane_words],
            lambda: _format_words_native(lane_words, f, as_json=as_json),
            lambda a, b: None if a == b else "lane_values differ",
        )
        return f, dict(zip(lane_keys, vals))
    return f, {l: word_value(w, f, as_json=as_json) for l, w in stored.items()}


def _uniform(r: dict, lanes: List[int]) -> bool:
    """Every stored lane holds the same word (words decide: two NaN payloads print alike)."""
    words = [w for l, w in zip(lanes, r["lanes"]) if (r["stored"] >> l) & 1]
    return bool(words) and all(w == words[0] for w in words[1:])


def _lane_span(lanes) -> str:
    lanes = list(lanes)
    if lanes and lanes == list(range(lanes[0], lanes[0] + len(lanes))):
        return f"{lanes[0]}-{lanes[-1]}" if len(lanes) > 1 else str(lanes[0])
    return ",".join(map(str, lanes))


# The lanes a table shows when the request lists none: eight fit a terminal line.
TABLE_DEFAULT_LANES = 8


def table_lanes(lanes: Sequence[int], listed: bool) -> List[int]:
    """The lanes a table shows: every lane a request listed, else the first eight of the
    default (all 32). A listed set is the request itself, so cutting it would drop lanes the
    caller asked for."""
    lanes = list(lanes)
    return lanes if listed else lanes[:TABLE_DEFAULT_LANES]


def encode(page: Dict[str, Any], fmt: str = "columns", doc: Optional[dict] = None,
           as_: Optional[str] = None, collapse_uniform: bool = False, listed: bool = False):
    """``page`` in ``fmt``; ``doc`` adds each row's pc and text. ``as_`` formats R/UR words and
    ``collapse_uniform`` prints a one-word record once; without them every shape is unchanged.
    ``listed``: the request named its lanes, so a table shows them all (:func:`table_lanes`)."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {list(FORMATS)}")
    if as_ is not None and as_ not in AS_FORMATS:
        raise ValueError(f"as must be one of {list(AS_FORMATS)}")
    if (as_ is not None or collapse_uniform) and fmt == "columns":
        raise ValueError("columns is the tab's wire form of the raw words: use rows, jsonl, "
                         "csv or table to decode or collapse")
    if collapse_uniform and fmt == "csv":
        raise ValueError("csv keeps one column per lane: use rows, jsonl or table to "
                         "collapse uniform records")
    lanes: List[int] = list(page["lanes"])
    meta = _row_meta(doc)
    if fmt == "columns":
        return dict(page, records=_wire.columnar(page["records"]))
    if fmt in ("rows", "jsonl"):
        out = []
        for r in page["records"]:
            m = meta.get(r["row"], {})
            f, vals = _lane_values(r, lanes, as_, m.get("sass"), as_json=True)
            rec = {"seq": r["seq"], "row": r["row"], "pc": m.get("pc"),
                   "sass": m.get("sass"), "dest": _dest(r), "mask": r["mask"],
                   "stored": r["stored"]}
            if r.get("kind") in READ_KIND_CLASS or r.get("kind") == "map":
                # a source register or a TMA row's map as the row read it, recorded before the row ran (§3b)
                rec["read"] = True
            if r.get("tma"):
                rec["tma"] = r["tma"]
            if r.get("addr"):
                a = r["addr"]
                rec["addr"] = {"space": a.get("space"), "operand": a.get("operand"),
                               **({"access": a["access"]} if a.get("access") else {}),
                               "lanes": {l: v for l, v in zip(lanes, a.get("lanes") or [])
                                         if v is not None}}
            if f is not None:
                rec["as"] = f
            note = _wait_note(r, m)
            if note:
                rec["note"] = note
            if collapse_uniform and _uniform(r, lanes):
                rec["uniform"] = next(iter(vals.values()))
                rec["stored_lanes"] = len(vals)
            else:
                rec["lanes"] = vals
            out.append(rec)
        if fmt == "rows":
            return dict(page, records=out)
        head = {k: v for k, v in page.items() if k != "records"}
        if as_ is not None:
            head["as"] = as_
        dump = lambda o: json.dumps(o, separators=(",", ":"), allow_nan=False)  # noqa: E731
        return "\n".join([dump({"page": head})] + [dump(rec) for rec in out]) + "\n"
    buf = io.StringIO()
    if fmt == "csv":
        # a page holding an AR record gets a last `note` column: where its value was taken; one holding an
        # address (§3b) an `address` column after it
        with_note = any(r.get("kind") == "AR" for r in page["records"])
        with_addr = any(r.get("addr") for r in page["records"])
        with_tma = any(r.get("tma") for r in page["records"])
        buf.write(",".join(["seq", "row", "pc", "sass", "dest", "mask", "stored"]
                           + [f"lane{l}" for l in lanes] + (["note"] if with_note else [])
                           + (["address"] if with_addr else []) + (["tma"] if with_tma else []))
                  + "\n")
        for r in page["records"]:
            m = meta.get(r["row"], {})
            sass = str(m.get("sass") or "").replace('"', '""')
            cells = [str(r["seq"]), str(r["row"]), str(m.get("pc", "")), f'"{sass}"',
                     _dest(r), f"0x{r['mask']:08x}", f"0x{r['stored']:08x}"]
            f, vals = _lane_values(r, lanes, as_, m.get("sass"), as_json=False)
            cells += [(f"0x{vals[l]:08x}" if f is None else vals[l]) if l in vals else "" for l in lanes]
            if with_note:
                note = _wait_note(r, m) or ""
                cells.append('"' + note.replace('"', '""') + '"' if note else "")
            if with_addr:
                cells.append(_addr_text(r, lanes, lanes))
            if with_tma:
                tma = _tma_text(r)
                cells.append('"' + tma.replace('"', '""') + '"' if tma else "")
            buf.write(",".join(str(c) for c in cells) + "\n")
        return buf.getvalue()
    # table
    matched = page.get("matched")
    head = f"warp {page['warp']}: {page['count']} of {page['total']} record(s) from offset " \
           f"{page['offset']}" if matched is None else \
           f"warp {page['warp']}: {page['count']} of {matched} matching record(s) " \
           f"({page['total']} held) from offset {page['offset']}"
    head += ((f", {page['lost']} later record(s) dropped" + (
                 f" (the newest, #{page['newest']['seq']}, at row {page['newest']['row']})"
                 if page.get("newest") else "") if page.get("keep") == KEEP_FIRST else
              f", {page['lost']} overwritten") if page.get("lost") else "") \
        + (f"; {'; '.join(page['notes'])}" if page.get("notes") else "")
    shown = table_lanes(lanes, listed)
    cut = len(lanes) > len(shown)
    if cut:
        # say where the cut is read and how to see the rest (a bank-conflict question needs all 32)
        nxt = lanes[len(shown):len(shown) + TABLE_DEFAULT_LANES]
        head += (f"; lanes {_lane_span(shown)} of {len(lanes)} shown (a table holds "
                 f"{TABLE_DEFAULT_LANES} unless the request lists its lanes: "
                 f"lanes: [{', '.join(map(str, nxt))}] for the next, a list of all "
                 f"{len(lanes)} lanes, or format \"csv\" or \"rows\" for every lane)")
    buf.write(head + "\n")
    cells, width = [], 10
    for r in page["records"]:
        m = meta.get(r["row"], {})
        f, vals = _lane_values(r, lanes, as_, m.get("sass"), as_json=False)
        if collapse_uniform and _uniform(r, lanes):
            v = next(iter(vals.values()))
            words = [f"= {v if f is not None else f'{v:#010x}'} ({len(vals)} lanes)"]
        else:
            words = [(str(vals[l]) if f is not None else f"{vals[l]:#010x}") if l in vals
                     else "—" for l in shown]
            width = max([width] + [len(w) for w in words])
        cells.append((r, m, words, f))
    buf.write(f"{'seq':>5} {'row':>4} {'pc':>6} {'dest':<5} {'exec':>8}  "
              + " ".join(f"{'l' + str(l):>{width}}" for l in shown)
              + ("  …" if cut else "") + "  sass\n")
    for r, m, words, f in cells:
        pc = m.get("pc")
        if len(words) == 1 and words[0].startswith("= "):
            lane_text = f"{words[0]:<{(width + 1) * len(shown) - 1}}"
            more = ""
        else:
            lane_text = " ".join(f"{w:>{width}}" for w in words)
            more = "  …" if cut else ""
        addr = _addr_text(r, lanes, shown)
        tma = _tma_text(r)
        buf.write(f"{r['seq']:>5} {r['row']:>4} {(f'{pc:#x}' if pc is not None else ''):>6} "
                  f"{_dest(r):<5} {r['mask']:#010x}  " + lane_text + more
                  + (f"  [{f}]" if f is not None and as_ == "auto" else "")
                  + f"  {m.get('sass', '')}" + (f"  @ {addr}" if addr else "")
                  + (f"  @ {tma}" if tma else "") + "\n")
    return buf.getvalue()

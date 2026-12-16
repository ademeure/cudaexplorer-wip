"""Immediate spellings: the assembler takes a 32-bit immediate only in the spelling its field decodes to
(``ISETP ... 0xffc0ffee`` is refused where ``-0x3f0012`` assembles). When a row does not assemble,
:func:`variants` lists other spellings of the same value (the same 32 bits; a float rounded to the op's
width) for the binder to retry. Nothing here changes a value, and :func:`why` names the spelling to write.
"""
from __future__ import annotations

import itertools
import math
import re
import struct
from typing import Dict, List, Optional, Tuple

_INT_RE = re.compile(r"^([+-]?)(0[xX][0-9a-fA-F]+|\d+)$")
_FLOAT_RE = re.compile(
    r"^([+-]?)(?:(?:\d+\.\d*|\.\d+|\d+(?=[eEfF]))(?:[eE][+-]?\d+)?[fF]?"
    r"|inf(?:inity)?|nan)$", re.I)
_MAX_COMBOS = 32


def _split_top(operands: str) -> List[str]:
    out, depth, cur = [], 0, []
    for ch in operands:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _head(text: str) -> Tuple[str, str, str]:
    """(guard, opcode, operand text) of one row's text."""
    t = text.strip().rstrip(";").strip()
    guard = ""
    if t.startswith("@"):
        guard, _, t = t.partition(" ")
        t = t.strip()
    op, _, rest = t.partition(" ")
    return guard, op, rest.strip()


def _float_op(opcode: str) -> bool:
    """An opcode whose immediate reads a float: keeping the 32 bits there would change the value, so only
    float spellings are retried."""
    base = opcode.split(".")[0]
    return base[:1] in ("F", "D", "H") and base not in ("FLO", "F2F", "F2I", "F2FP", "I2F", "DEPBAR")


def _is_f64(opcode: str) -> bool:
    base = opcode.split(".")[0]
    return base.startswith("D") or ".F64" in opcode.upper()


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _kind(tok: str) -> Optional[str]:
    t = tok.strip()
    if _INT_RE.match(t):
        return "int"
    if _FLOAT_RE.match(t):
        return "float"
    return None


def _int_spellings(tok: str) -> Optional[List[str]]:
    """Every spelling of the 32 bits an integer token names, as written first; None when it does not fit."""
    m = _INT_RE.match(tok.strip())
    sign, body = m.group(1), m.group(2)
    n = int(body, 16 if body[:2].lower() == "0x" else 10)
    if sign == "-":
        n = -n
    if not -(1 << 31) <= n < (1 << 32):
        return None
    u = n & 0xFFFFFFFF
    s = u - (1 << 32) if u >= (1 << 31) else u
    out = [tok.strip(), f"0x{u:x}", str(u)]
    if s < 0:
        out += [f"-0x{-s:x}", str(s)]
    return list(dict.fromkeys(out))


def _float_value(tok: str) -> float:
    t = tok.strip().lower()
    neg = t.startswith("-")
    t = t.lstrip("+-")
    if t.startswith("inf"):
        v = math.inf
    elif t == "nan":
        v = math.nan
    else:
        v = float(t.rstrip("f") if not t.startswith("0x") else t)
    return -v if neg else v


def _float_spellings(tok: str, f64: bool) -> List[str]:
    v = _float_value(tok)
    if math.isnan(v):
        return [tok.strip(), "+QNAN"]
    if not f64:
        try:
            v = _f32(v)
        except OverflowError:
            v = math.copysign(math.inf, v)
    if math.isinf(v):
        return [tok.strip(), "+INF" if v > 0 else "-INF"]
    return list(dict.fromkeys([tok.strip(), repr(v)]))


def _bits_f32(tok: str) -> Optional[str]:
    """A float token's F32 bit pattern as an integer spelling, or None without clean bits."""
    try:
        v = _float_value(tok)
        return "0x%08x" % struct.unpack("<I", struct.pack("<f", v))[0]
    except (OverflowError, struct.error):
        return None


def operands_of(text: str) -> Tuple[str, str, List[str]]:
    g, op, rest = _head(text)
    return g, op, _split_top(rest) if rest else []


def variants(text: str) -> List[Tuple[str, str]]:
    """Other spellings of ``text`` with the same immediates, as ``(text, note)``, closest first; at most
    ``_MAX_COMBOS``."""
    g, op, ops = operands_of(text)
    f64 = _is_f64(op)
    fop = _float_op(op)
    choices: List[List[str]] = []
    changed = False
    for o in ops:
        k = _kind(o)
        sp = None
        if k == "int" and not fop:
            sp = _int_spellings(o)
        elif k == "float":
            sp = _float_spellings(o, f64)
        if sp and len(sp) > 1:
            choices.append(sp)
            changed = True
        else:
            choices.append([o.strip()])
    if not changed:
        return []
    out, seen = [], {text.strip()}
    for combo in itertools.islice(itertools.product(*choices), 4 * _MAX_COMBOS):
        row = " ".join(x for x in (g, op, ", ".join(combo)) if x)
        if row in seen:
            continue
        seen.add(row)
        out.append((row, "immediate respelled: "
                    + ", ".join(f"{a.strip()} -> {b}" for a, b in zip(ops, combo)
                                if a.strip() != b)))
        if len(out) >= _MAX_COMBOS:
            break
    return out


def bits_probes(text: str) -> List[str]:
    """Rows with a float operand's F32 bits in its place, asked of the assembler only to tell an integer
    operand from one that takes no immediate (:func:`why`), never adopted."""
    g, op, ops = operands_of(text)
    if _is_f64(op):
        return []
    out = []
    for i, o in enumerate(ops):
        bits = _bits_f32(o) if _kind(o) == "float" else None
        if bits is not None:
            out.append(" ".join(x for x in (g, op, ", ".join(
                bits if j == i else x.strip() for j, x in enumerate(ops))) if x))
    return out


def why(text: str, assembled: Dict[str, bool]) -> Optional[str]:
    """Why a row still does not assemble after every respelling when an immediate is the likely reason,
    else None. ``assembled`` maps each tried text to whether it assembled."""
    g, op, ops = operands_of(text)
    f64 = _is_f64(op)
    notes = []
    for o in ops:
        k = _kind(o)
        if k == "int" and _int_spellings(o) is None:
            notes.append(
                f"{o.strip()} does not fit 32 bits (an immediate is -0x80000000 "
                "to 0xffffffff); use a binder or a UR constant for a wider value")
        elif k == "float":
            v = _float_value(o)
            if not f64 and not (math.isnan(v) or math.isinf(v)):
                try:
                    _f32(v)
                except OverflowError:
                    notes.append(f"{o.strip()} is outside the F32 range")
                    continue
            bits = _bits_f32(o) if not f64 else None
            if bits is not None:
                alt = " ".join(x for x in (g, op, ", ".join(bits if x is o else x.strip() for x in ops)) if x)
                if assembled.get(alt):
                    notes.append(
                        f"{o.strip()} is a float but this operand is an integer: "
                        f"write its F32 bit pattern {bits} if you mean the bits")
                    continue
            if f64:
                notes.append(
                    f"{o.strip()}: an FP64 immediate keeps only the high 32 bits of the "
                    "double, so only a value exactly representable that way assembles "
                    "(1.5, 0.25, 2.0, ...); pass anything else through a binder")
            else:
                notes.append(f"{o.strip()}: this operand does not take a float "
                             "immediate in any spelling tried")
    return "; ".join(notes) if notes else None

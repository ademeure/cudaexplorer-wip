"""The SASS control-word layout (sm_75..sm_120a), in full-word bit positions (hi=True for a high word).
Values are raw bits: yield 1 means keep issuing, wbar/rbar 7 means no scoreboard. Pinned by the
corpus; change nothing without silicon evidence."""
from __future__ import annotations

from numbers import Integral
from typing import Dict, Mapping

__all__ = ["CTRL_FIELDS", "HI_SHIFT", "SCHED_MASK", "REUSE_MASK", "CTRL_MASK",
           "BARRIER_NONE", "CANON_STALL", "legality_ctrl", "get", "put", "unpack",
           "pack", "field_mask", "span", "format_span"]

#: field -> (full-word shift, width)
CTRL_FIELDS: Dict[str, tuple] = {
    "stall": (105, 4),   # issue-stall cycles
    "yield": (109, 1),   # raw 1 = keep issuing
    "wbar":  (110, 3),   # write scoreboard index, 7 = none
    "rbar":  (113, 3),   # read scoreboard index, 7 = none
    "wait":  (116, 6),   # scoreboard wait mask
    "reuse": (122, 4),   # operand-reuse hint bits
}
HI_SHIFT = 64
BARRIER_NONE = 7
#: the stall of the canonical legality word (regen-rs gen1 canonical_ctrl)
CANON_STALL = 4


def field_mask(field: str, *, hi: bool = False) -> int:
    shift, width = CTRL_FIELDS[field]
    return ((1 << width) - 1) << (shift - (HI_SHIFT if hi else 0))


#: stall|yield|wbar|rbar|wait: bits 105..121, contiguous; excludes reuse
SCHED_MASK = (field_mask("stall") | field_mask("yield") | field_mask("wbar")
              | field_mask("rbar") | field_mask("wait"))
REUSE_MASK = field_mask("reuse")
#: the whole control word, bits 105..125
CTRL_MASK = SCHED_MASK | REUSE_MASK


def legality_ctrl() -> int:
    """The neutral control word for synthesized probes. All-zero is not neutral: wbar/rbar 0
    request scoreboard 0, which nvdisasm refuses on control-pipe ops."""
    return (CANON_STALL << 105) | (BARRIER_NONE << 110) | (BARRIER_NONE << 113)


def get(word: int, field: str, *, hi: bool = False) -> int:
    """The raw value of ``field`` in ``word``."""
    shift, width = CTRL_FIELDS[field]
    return (word >> (shift - (HI_SHIFT if hi else 0))) & ((1 << width) - 1)


def put(word: int, field: str, value: int, *, hi: bool = False) -> int:
    """word with field set to value. A value that does not fit is a ValueError: a stall of 16
    silently becoming 0 turns a hazard pad into none."""
    shift, width = CTRL_FIELDS[field]
    v = value
    if type(value) is not int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"control field {field!r} requires an integer, got {value!r}")
        v = int(value)  # widen fixed-width integer scalars before shifting
    if not 0 <= v < (1 << width):
        raise ValueError(f"control field {field!r} = {value!r} does not fit its "
                         f"{width}-bit field (0..{(1 << width) - 1})")
    s = shift - (HI_SHIFT if hi else 0)
    return (word & ~(((1 << width) - 1) << s)) | (v << s)


def unpack(word: int, *, hi: bool = False) -> Dict[str, int]:
    """Every field's raw value, in layout order."""
    return {f: get(word, f, hi=hi) for f in CTRL_FIELDS}


def pack(fields: Mapping[str, int], word: int = 0, *, hi: bool = False) -> int:
    """``word`` with each field in ``fields`` set (others kept); range-checked."""
    unknown = set(fields) - set(CTRL_FIELDS)
    if unknown:
        raise KeyError(f"unknown control fields {sorted(unknown)}")
    for f, v in fields.items():
        word = put(word, f, v, hi=hi)
    return word


def format_span(fields: Mapping[str, int]) -> str:
    """The control span of raw fields, ``{S<stall> [Y] W<sb|-> R<sb|-> B<sb,..|->}``; Y means the
    raw yield bit is 0."""
    parts = ["S%d" % fields["stall"]]
    if not fields["yield"]:
        parts.append("Y")
    for key, field in (("W", "wbar"), ("R", "rbar")):
        v = fields[field]
        parts.append(key + ("-" if v == BARRIER_NONE else "%d" % v))
    waits = ",".join(str(k) for k in range(CTRL_FIELDS["wait"][1])
                     if (fields["wait"] >> k) & 1)
    parts.append("B" + (waits or "-"))
    return "{" + " ".join(parts) + "}"


def span(word: int, *, hi: bool = False) -> str:
    """The control span of word, the spelling KernelScope, inline SASS and kbox sass share."""
    return format_span(unpack(word, hi=hi))


# The fields tile bits 105..121 with no gap or overlap; reuse sits above.
assert SCHED_MASK == ((1 << 17) - 1) << 105
assert SCHED_MASK & REUSE_MASK == 0


def only_waits_longer(new_hi: int, old_hi: int) -> bool:
    """Is the control word of ``new_hi`` the one of ``old_hi``, at most with a longer stall or more
    scoreboard waits (each a high 64-bit word)? Such a word issues no earlier than the original did."""
    loose = field_mask("stall", hi=True) | field_mask("wait", hi=True)
    if (new_hi ^ old_hi) & (CTRL_MASK >> 64) & ~loose:
        return False
    if get(new_hi, "stall", hi=True) < get(old_hi, "stall", hi=True):
        return False
    return get(old_hi, "wait", hi=True) & ~get(new_hi, "wait", hi=True) == 0

"""The control word as a dict of named fields, and its editable one-line spelling.

roundtrip's JSONL `control` and sass_assemble's `control=` share the field names
stall, yield, wr_barrier, rd_barrier and wait_mask; the layout is rsi_core.ctrl's.
The text form is `stall=5 yield=1 wrbar=- rdbar=- wait=0x00 reuse=0x0` (barrier 7
spelled `-`). Pure: no I/O, stdlib and rsi_core only, so parity_check and the
golden recorder load it as is.
"""
from __future__ import annotations

import re

from rsi_core import ctrl

#: (dict name, shift, width) in layout order; reuse (bits 122-125) is not a field here
FIELDS = tuple((name, *ctrl.CTRL_FIELDS[field]) for name, field in (
    ("stall", "stall"), ("yield", "yield"), ("wr_barrier", "wbar"),
    ("rd_barrier", "rbar"), ("wait_mask", "wait")))

_SHIFT_MASK = tuple((name, shift, (1 << width) - 1) for name, shift, width in FIELDS)
# the compact codec runs once per corpus row under --full, so its two helpers are straight-line
(_S0, _M0), (_S1, _M1), (_S2, _M2), (_S3, _M3), (_S4, _M4) = ((s, m) for _n, s, m in _SHIFT_MASK)
_REUSE_SHIFT, _REUSE_WIDTH = ctrl.CTRL_FIELDS["reuse"]
_REUSE_MASK = (1 << _REUSE_WIDTH) - 1
_NONE = ctrl.BARRIER_NONE


def fields_of(ic: int) -> dict:
    """{name: raw value} of a word's scheduling fields (bits 105-121)."""
    return {name: (ic >> shift) & mask for name, shift, mask in _SHIFT_MASK}


def values_of(ic: int) -> list:
    """The scheduling fields as a list in layout order (the compact JSONL `c`)."""
    return [(ic >> _S0) & _M0, (ic >> _S1) & _M1, (ic >> _S2) & _M2, (ic >> _S3) & _M3, (ic >> _S4) & _M4]


def word_of(fields: dict) -> int:
    """Bits 105-121 from a field dict. Each value is masked to its width: the round
    trip packs only fields it decoded from a word, so they always fit."""
    word = 0
    for name, shift, mask in _SHIFT_MASK:
        word |= (fields[name] & mask) << shift
    return word


def word_of_values(values) -> int:
    """word_of for a list in layout order (the compact JSONL `c`). A row missing a
    field is an IndexError, never a zero: a truncated row must not decode."""
    return (((values[0] & _M0) << _S0) | ((values[1] & _M1) << _S1) | ((values[2] & _M2) << _S2)
            | ((values[3] & _M3) << _S3) | ((values[4] & _M4) << _S4))


def format_sched(ic: int) -> str:
    """The editable spelling of a word's control fields and reuse nibble."""
    f = fields_of(ic)
    wrbar = "-" if f["wr_barrier"] == _NONE else f["wr_barrier"]
    rdbar = "-" if f["rd_barrier"] == _NONE else f["rd_barrier"]
    reuse = (ic >> _REUSE_SHIFT) & _REUSE_MASK
    return (f"stall={f['stall']} yield={f['yield']} wrbar={wrbar} rdbar={rdbar} "
            f"wait=0x{f['wait_mask']:02x} reuse=0x{reuse:x}")


_KEY_RE = {key: re.compile(rf"{key}\s*=\s*(\S+)")
           for key in ("stall", "yield", "wrbar", "rdbar", "wait", "reuse")}


def parse_sched(text: str) -> int:
    """Bits 105-125 from an editable spelling. A missing key takes its neutral value
    (barriers `-`); each value is masked to its width."""
    def value(key, default):
        m = _KEY_RE[key].search(text)
        return int(m.group(1) if m else default, 0)

    def barrier(key):
        m = _KEY_RE[key].search(text)
        token = m.group(1) if m else "-"
        return _NONE if token == "-" else int(token, 0)

    fields = {"stall": value("stall", "0"), "yield": value("yield", "0"),
              "wr_barrier": barrier("wrbar"), "rd_barrier": barrier("rdbar"),
              "wait_mask": value("wait", "0x0")}
    return word_of(fields) | ((value("reuse", "0x0") & _REUSE_MASK) << _REUSE_SHIFT)

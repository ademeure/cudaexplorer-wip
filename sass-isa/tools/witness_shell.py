"""Bit-window helpers and the canonical witness shell that witness_search.py starts from.

A shell is a deterministic proposal of an instruction word for one schema variant: its opcode,
reserved bits and predicate written, small distinct operand values so that operands stay apart, and
the modifier values its sample disassembly suggests. It is only a proposal: the router and nvdisasm
decide whether it is legal. No instruction, opcode or token vocabulary lives here; everything comes
from the variant.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthlib as S  # noqa: E402

CTRL_LO = 105
# Scoreboard fields: write barrier 110-112, read barrier 113-115; 7 = no barrier.
CTRL_SB_LO, CTRL_SB_LEN = 110, 6


def setf(ic, start, length, value):
    mask = ((1 << length) - 1) << start
    return ((ic & ~mask) | ((value & ((1 << length) - 1)) << start)) & S.MASK128


def set_bits(ic, bits, value):
    for i, bit in enumerate(sorted(bits)):
        ic = setf(ic, bit, 1, (value >> i) & 1)
    return ic & S.MASK128


def set_windows(ic, wins, value):
    shift = 0
    for start, length in wins:
        ic = setf(ic, start, length,
                  (value >> shift) & ((1 << length) - 1))
        shift += length
    return ic & S.MASK128


def windows(obj):
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("bits"), list):
        return [list(w) for w in obj["bits"]
                if isinstance(w, (list, tuple)) and len(w) == 2]
    if isinstance(obj.get("start"), int) and obj.get("len"):
        return [[obj["start"], obj["len"]]]
    return []


def window_bits(obj):
    return {b for start, length in windows(obj)
            for b in range(start, start + length)}


def head_tokens(sass):
    """The modifier tokens of an instruction's head: `@P0 LDG.E.128 R0, ...` gives E and 128."""
    parts = S.norm_sass(sass or "").split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].split(".")[1:] if parts else []


def canonical_witness(v, salt=0):
    """Deterministic legal-shell proposal for a variant; the oracle decides legality. Routing and
    reserved values are applied last; small distinct operand values keep operands alignable, and
    `salt` varies them."""
    ic = 0
    parts = v.get("opcode_parts") or ([v["opcode"]] if v.get("opcode") else [])
    for r in v.get("reserved_bits") or []:
        if isinstance(r.get("start"), int) and r.get("len"):
            ic = setf(ic, r["start"], r["len"], r.get("value", 0))
    p = v.get("predicate") or {}
    if isinstance(p.get("start"), int) and p.get("len"):
        ic = setf(ic, p["start"], p["len"], salt % min(4, 1 << p["len"]))
    for j, o in enumerate(v.get("operands") or []):
        kind = str(o.get("kind") or "")
        for start, length in windows(o):
            if start >= CTRL_LO:
                continue
            value = salt if kind not in ("R", "UR", "P", "UP") else salt + j + 1
            ic = setf(ic, start, length, value & ((1 << min(length, 5)) - 1))
        for q, sub in enumerate(o.get("sub_operands") or []):
            for start, length in windows(sub):
                if start < CTRL_LO:
                    value = salt + j + q + 1
                    ic = setf(ic, start, length,
                              value & ((1 << min(length, 5)) - 1))
    # Prefer the samples' modifier context over a zero field: some opcode points accept only one
    # scope/type value. Still only a proposal.
    sample_toks = set(head_tokens(v.get("sample_disasm") or ""))
    for g in v.get("modifier_groups") or []:
        gw = windows(g)
        vals = g.get("values") or {}
        if not gw or not isinstance(vals, dict):
            continue
        # A group's `witness_value`, where the schema has one, wins over the sample hint, so the
        # witness does not depend on the metadata it refreshes.
        witness_value = g.get("witness_value")
        if isinstance(witness_value, int) and str(witness_value) in vals:
            ic = set_windows(ic, gw, witness_value)
            continue
        matches = []
        for raw, token in vals.items():
            toks = [t for t in str(token).split(".") if t]
            if toks and all(t in sample_toks for t in toks):
                try:
                    matches.append((len(toks), int(raw)))
                except (TypeError, ValueError):
                    pass
        if matches:
            _score, value = max(matches)
            ic = set_windows(ic, gw, value)
    # Witness metadata, not decoder semantics; hard opcode constraints below still win.
    for override in v.get("witness_overrides") or []:
        ow = windows(override)
        if ow and isinstance(override.get("value"), int):
            ic = set_windows(ic, ow, override["value"])
    # All-zero control names SB0 as write and read barrier, which the oracle rejects on control-flow
    # roots; bits 110-115 = 63 is "no barrier".
    if not any(isinstance(r.get("start"), int)
               and r["start"] <= CTRL_SB_LO < r["start"] + (r.get("len") or 0)
               for r in v.get("reserved_bits") or []):
        ic = setf(ic, CTRL_SB_LO, CTRL_SB_LEN, (1 << CTRL_SB_LEN) - 1)
    for p in parts:
        if isinstance(p.get("start"), int) and p.get("len") and "value" in p:
            ic = setf(ic, p["start"], p["len"], p["value"])
    return ic & S.MASK128

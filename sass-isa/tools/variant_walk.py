"""A schema variant's modifier carriers, walked the same way by every reader that writes them.

modcombo.py uses it for the base word of a synthesis (base_ic plus the single-valued groups), and
isa_forms.py for the axes of the form enumeration. A group's windows are its `bits: [[start, len],
...]` when it has them, else its `start`/`len`; groups that sit on exactly the same windows, at any
depth of the variant, are one carrier whose value menu is the union of their declarations.
"""
from __future__ import annotations

import copy
from typing import Iterator


def _is_valid_option(tok) -> bool:
    if tok is None:
        return False
    t = str(tok)
    if t == "":
        return False
    for comp in t.replace(":", ".").split("."):
        if comp == "" or comp.startswith("INVALID") or comp.startswith("???"):
            return False
    return True


def group_windows(g: dict) -> list[tuple[int, int]]:
    if g.get("bits"):
        return [(int(s), int(l)) for s, l in g["bits"]]
    if g.get("start") is None or g.get("len") is None:
        return []
    return [(int(g["start"]), int(g["len"]))]


def write_bits(ic: int, wins: list[tuple[int, int]], value: int) -> int:
    off = 0
    for st, ln in wins:
        mask = (1 << ln) - 1
        chunk = (value >> off) & mask
        ic = (ic & ~(mask << st)) | (chunk << st)
        off += ln
    return ic


def group_options(g: dict) -> tuple[list[int], list[int]]:
    """Every declared raw value of the group, and those whose token is not reserved."""
    vals = sorted(int(k) for k in (g.get("values") or {}))
    valid = [v for v in vals if _is_valid_option((g.get("values") or {}).get(str(v)))]
    return vals, valid


def iter_modifier_groups(v: dict) -> Iterator[dict]:
    """Yield every modifier group that contributes to rendering: the variant's own, its operands'
    and its sub-operands'. Groups on the same windows collapse into one synthetic group whose raw
    menu is the union of every declaration at those windows."""
    by_wins: dict[tuple[tuple[int, int], ...], dict] = {}

    def add(g):
        if not isinstance(g, dict):
            return
        wins = tuple(group_windows(g))
        if not wins:
            return
        cur = by_wins.get(wins)
        if cur is None:
            cur = copy.deepcopy(g)
            cur["bits"] = [list(w) for w in wins]
            cur.pop("start", None)
            cur.pop("len", None)
            cur["values"] = dict(g.get("values") or {})
            by_wins[wins] = cur
        else:
            vals = cur.setdefault("values", {})
            for raw, text in (g.get("values") or {}).items():
                vals.setdefault(str(raw), text)

    for group in v.get("modifier_groups") or []:
        add(group)
    for operand in v.get("operands") or []:
        add(operand.get("modifier_group"))
        for group in operand.get("extra_modifier_groups") or []:
            add(group)
        for sub in operand.get("sub_operands") or []:
            add(sub.get("modifier_group"))
            for group in sub.get("extra_modifier_groups") or []:
                add(group)
    yield from by_wins.values()


def variant_fixed_groups(v: dict) -> list[tuple[list[tuple[int, int]], int]]:
    """Groups with exactly one declared value, each (windows, value): pin them to it."""
    out = []
    for g in iter_modifier_groups(v):
        wins = group_windows(g)
        vals, _ = group_options(g)
        if wins and len(vals) == 1:
            out.append((wins, vals[0]))
    return out


def base_ic(v: dict) -> int:
    """The variant's reserved bits and opcode written over zero, with the predicate set to PT."""
    ic = 0
    for rb in v.get("reserved_bits") or []:
        ic = write_bits(ic, [(int(rb.get("start", 0)), int(rb.get("len", 0)))], int(rb.get("value", 0)))
    parts = v.get("opcode_parts") or ([v["opcode"]] if v.get("opcode") else [])
    for p in parts:
        if "value" not in p:
            continue
        ic = write_bits(ic, [(int(p.get("start", 0)), int(p.get("len", 0)))], int(p["value"]))
    pred = v.get("predicate")
    if pred and pred.get("len"):
        ln = int(pred["len"])
        # PT = selector 7 with negate bit clear (raw 7 for both 3/4-bit forms); nvdisasm elides it.
        ic = write_bits(ic, [(int(pred["start"]), ln)], 7 if ln >= 3 else (1 << ln) - 1)
    return ic

"""Plain words for a block row the assembler refuses: how many forms of the row's opcode the arch has, and
the operand rule each group of them broke. The words come from the assembler's own per-candidate reasons
(``AssembleError.reasons``, each ``"<variant key>: <why>"`` or ``"<variant key>-><routed key>: <why>"``,
regen-rs assembler/mod.rs), so they state the arch's schema and never guess a form. The variant keys
themselves are opaque ids, so the words count forms rather than name them. The engine keeps at most
``ENGINE_REASONS_MAX`` reasons, so the words count the forms it reported, and claim nothing about every form
of the opcode when the list may have been cut."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

#: regen-rs assembler/mod.rs keeps the first 40 reasons (``take(40)``)
ENGINE_REASONS_MAX = 40
_REASON = re.compile(r"^(?P<form>[^\s:]+?)(?:->[^\s:]+)?: (?P<why>.+)$")
_PRED = re.compile(r"^predicate kind (?P<text>\w+) != (?P<form>\w+)$")
_KIND = re.compile(r"^kind (?P<text>\w+) != (?P<form>\w+)$")
_NO_SLOT = re.compile(r"^(?P<n>\d+) text operand\(s\) had no slot$")
_IMM = re.compile(r"^imm vs field kind (?P<form>\w+)$")
#: the guard, the opcode (``op``) and its dotted modifiers, which are not operands
_MNEMONIC = re.compile(r"^\s*(?:@!?U?P(?:T|\d+)\s+)?(?P<op>[A-Za-z_][A-Za-z0-9_]*)(?:\.[A-Za-z0-9_]+)*")
_FILE_WORDS = {"R": "a per-lane register (R)", "UR": "a uniform register (UR)", "P": "a predicate (P)",
               "UP": "a uniform predicate (UP)", "I": "an immediate", "CONST": "a constant-bank operand"}
_MAX_GROUPS = 6


def _file(kind: str) -> str:
    return _FILE_WORDS.get(kind, kind)


def _operands(text: str) -> List[str]:
    """The row's operands as written, after its guard and opcode."""
    m = _MNEMONIC.match(text or "")
    rest = (text or "")[m.end():] if m else ""
    return [o.strip() for o in rest.split(";")[0].split(",") if o.strip()]


def _why(why: str, operands: List[str]) -> str:
    """One reason in plain words; a reason with no known shape is kept as the engine wrote it."""
    if m := _PRED.match(why):
        return f"take {_file(m['form'])} as the guard, where the row's guard is {_file(m['text'])}"
    if m := _KIND.match(why):
        return f"take {_file(m['form'])} where the row has {_file(m['text'])}"
    if m := _NO_SLOT.match(why):
        # the forms bind operands left to right, so the ones left over are the row's last n
        n = int(m["n"])
        left = operands[-n:] if 0 < n <= len(operands) else []
        return (f"cannot place {', '.join(left)} where the row puts {'it' if n == 1 else 'them'}" if left
                else f"have no slot for the row's last {n} operand(s)")
    if m := _IMM.match(why):
        return f"take {_file(m['form'])} where the row has an immediate"
    if why == "text has a guard predicate but variant has none":
        return "take no guard predicate"
    return f"refuse it: {why}"


def explain(text: str, reasons: Sequence[str], arch: str) -> Optional[str]:
    """A sentence giving how many forms of ``text``'s opcode the assembler reported on ``arch`` and the first
    rule each group of them broke, or None when the reasons name no form."""
    first: Dict[str, str] = {}
    for r in reasons or ():
        m = _REASON.match(r) if isinstance(r, str) else None
        if m is not None:
            first.setdefault(m["form"], m["why"])
    if not first:
        return None
    m = _MNEMONIC.match(text or "")
    op = m["op"] if m else "this opcode"
    n = len(first)
    cut = len(reasons) >= ENGINE_REASONS_MAX
    guards = [_PRED.match(why) for why in first.values()]
    if all(guards) and not cut:
        # every form the engine reported refused the guard: the rule is the guard's register file
        have = sorted({g["form"] for g in guards})
        want = guards[0]["text"]
        return (f"On {arch} each of the {n} form(s) of {op} the assembler reported takes "
                f"{' or '.join(_file(k) for k in have)} as the guard, so {_file(want)} cannot guard it.")
    operands = _operands(text)
    groups = Counter(_why(why, operands) for why in first.values()).most_common()
    shown = groups[:_MAX_GROUPS]
    rest = sum(c for _w, c in groups[_MAX_GROUPS:])
    counted = (f"the first {n} form(s) of {op} the assembler reported (it keeps {ENGINE_REASONS_MAX} reasons)"
               if cut else f"the {n} form(s) of {op} the assembler reported")
    return (f"On {arch} none of {counted} encodes this row: "
            + "; ".join(f"{c} form(s) {w}" for w, c in shown)
            + (f"; {rest} more refuse it for other reasons" if rest else "") + ".")

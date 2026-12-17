"""What KernelBox's def-use warnings about a block's wide writes mean (field notes 2.14, 2.19).

The check is path-insensitive: it cannot know whether the half a wide destination writes implicitly is
live. Bind can: every register a block writes is a binder's own unit or scratch proven dead across the
region, so such a write is no clobber. Only a register in neither set keeps the warning's words.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

_WARN_RE = re.compile(r"reads (U?R\d+) (?:BEFORE|whose nearest def is) edited instruction \d+ .*?writing it IMPLICITLY")
_REG_RE = re.compile(r"\bU?R\d+\b")


def owned_registers(bind: Any) -> Set[str]:
    """Every physical R/UR register the instance's binders and scratch hold."""
    mapping = bind.mapping if hasattr(bind, "mapping") else bind.get("mapping") or {}
    out: Set[str] = set()
    for v in mapping.values():
        out.update(_REG_RE.findall(str(v)))
    return out


def classify(ops: List[Dict[str, Any]], binds: Dict[Any, Any],
             forced: bool = False) -> Tuple[List[str], List[str]]:
    """``(benign_notes, real_warnings)``: at most one summary line, and the warnings about registers the
    block does not own."""
    benign: Dict[Any, Set[str]] = {}
    real: List[str] = []
    if forced:
        # a forced build skipped bind's ownership checks, so the mapping proves nothing
        return [], [str(w) for o in ops for w in o.get("defuse_warnings") or []]
    for o in ops:
        key = (o.get("function"), o.get("block"), o.get("instance"))
        bind = binds.get(key)
        owned = owned_registers(bind) if bind is not None else set()
        for w in o.get("defuse_warnings") or []:
            m = _WARN_RE.search(str(w))
            if m and m.group(1) in owned:
                benign.setdefault(key, set()).add(m.group(1))
            else:
                real.append(str(w))
    notes = []
    for key, regs in sorted(benign.items(), key=lambda kv: str(kv[0])):
        n = len(regs)
        notes.append(
            f"def-use: {n} wide-write warning(s) in block {key[1]} name "
            f"{', '.join(sorted(regs, key=lambda r: (len(r), r)))}, registers the block "
            "owns (its binders' units or scratch dead across the region): not a correctness "
            "issue, the reader sees the value the CUDA variable now holds")
    return notes, real

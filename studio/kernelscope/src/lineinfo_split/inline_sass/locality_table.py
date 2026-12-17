"""The constant bytes the driver fills on sm_100-class parts: ``c[0x0][0x40..0xbf]`` holds the
locality table that a CUDA 13.5 ``%locality_domain`` read indexes by ``SR_VIRTID[28:22]``
(sides.md at tag archive-tier1-20261129 2.2). Nothing in a cubin asks for it, so a block that loads from it reads
whatever the driver left there; a kernel compiled to read it already does, and its own loads are kept.

The bind refuses a block load whose address needs no register and falls in the table
(``driver_locality_table``, forceable): an immediate, or an ``RZ``/``URZ`` base. A register base is
never refused, because its value is not known here (``MOV R4, 0x340`` then ``c[0x0][R4+0x40]`` reads
the parameter at 0x380). The original kernel counts as reading the table when any of its loads may (a
register base beside an immediate in the table counts), because that is what the 13.5 lowering
compiles to."""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

from .errors import InlineSassError

CODE = "driver_locality_table"
TABLE = (0x40, 0xC0)
_WIDTH = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "64": 8, "128": 16}
_LOAD_RE = re.compile(
    r"^(?P<pred>@!?U?P\w+\s+)?(?:LDC|LDCU|ULDC)(?P<mods>(?:\.\w+)*)\s+[^,]+,\s*"
    r"c\[0x0\]\[(?:(?P<base>U?R\w+)\s*(?:\+\s*(?P<off>0x[0-9a-fA-F]+))?|(?P<imm>0x[0-9a-fA-F]+))\]")
_ZERO = ("RZ", "URZ")


def sm100_class(arch: str) -> bool:
    return bool(re.match(r"sm_10\d", str(arch or "")))


def _width(mods: str) -> int:
    return next((_WIDTH[x] for x in mods.split(".") if x in _WIDTH), 4)


def _hits(lo: int, width: int) -> bool:
    return lo < TABLE[1] and lo + width > TABLE[0]


def _load(text: str):
    """``(base register or None, immediate, width)`` of a ``c[0x0][...]`` load, else None."""
    m = _LOAD_RE.match(text.strip())
    if m is None:
        return None
    if m["imm"] is not None:
        return None, int(m["imm"], 16), _width(m["mods"])
    base = None if m["base"] in _ZERO else m["base"]
    return base, int(m["off"] or "0x0", 16), _width(m["mods"])


def may_read_table(text: str) -> bool:
    """Whether a row may load a byte of ``c[0x0][0x40..0xbf]``: its immediate does, whatever its
    register base holds (the generous reading, for the kernel's own loads)."""
    got = _load(text)
    return got is not None and _hits(got[1], got[2])


def known_table_loads(rows: Iterable[str]) -> List[str]:
    """The rows whose load address needs no register and falls in the table."""
    return [str(t).strip() for t in rows
            if (got := _load(str(t))) is not None and got[0] is None and _hits(got[1], got[2])]


def refusal(arch: str, function: str, function_texts: Iterable[str],
            block_rows: Iterable[str]) -> Optional[InlineSassError]:
    """The refusal of a block that loads the table in a function that never did, else None."""
    if not sm100_class(arch):
        return None
    added = known_table_loads(block_rows)
    if not added or any(may_read_table(t) for t in function_texts):
        return None
    return InlineSassError(
        "driver_locality_table", f"function {function}: the block loads {added[0]!r}, and c[0x0][0x40..0xbf] is a "
        f"driver-owned region on {arch}: the locality table a %locality_domain read indexes. "
        "The original kernel never reads it, and what the driver "
        "leaves there for such a kernel is not known, so the block's value would be a guess",
        detail={"function": function, "rows": added[:4]},
        hint="read the side from an sm_side fill (help {topic: \"sides\"}), or build the kernel "
             "from CUDA source that reads %locality_domain so the original kernel loads the table "
             "(help {topic: \"inline_sass_reference\"} shows that lowering); force ships the load "
             "as written")
